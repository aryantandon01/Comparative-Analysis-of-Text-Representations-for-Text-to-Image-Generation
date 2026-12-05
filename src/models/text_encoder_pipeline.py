from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn

from src.datasets.cub import collate_caption_batch
from src.datasets.tokenization import WhitespaceTokenizer
from src.encoders.albert_encoder import AlbertTextEncoder
from src.encoders.base import ProjectionHead, TextEncoderOutput, l2_normalize
from src.encoders.bilstm_encoder import BiLSTMTextEncoder
from src.encoders.roberta_encoder import RobertaTextEncoder

EncoderName = Literal["bilstm", "albert", "roberta"]


def build_encoder(name: EncoderName, config: dict[str, Any]) -> nn.Module:
    if name == "bilstm":
        return BiLSTMTextEncoder(
            vocab_size=config["vocab_size"],
            embedding_dim=config.get("embedding_dim", 300),
            hidden_dim=config.get("hidden_dim", 256),
            glove_path=config.get("glove_path"),
            word2idx=config.get("word2idx"),
        )
    if name == "albert":
        return AlbertTextEncoder(
            pooling=config.get("pooling", "masked_mean"),
            freeze=config.get("freeze_backbone", True),
            max_length=config.get("max_length", 64),
        )
    if name == "roberta":
        return RobertaTextEncoder(
            pooling=config.get("pooling", "masked_mean"),
            freeze=config.get("freeze_backbone", True),
            max_length=config.get("max_length", 64),
        )
    raise ValueError(f"Unknown encoder: {name}")


class TextEncoderPipeline(nn.Module):
    """Encoder + shared projection head."""

    def __init__(
        self,
        encoder: nn.Module,
        projection_dim: int = 256,
        normalize_output: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.projection = ProjectionHead(encoder.output_dim, projection_dim)
        self.normalize_output = normalize_output

    def encoder_frozen(self) -> bool:
        return not any(p.requires_grad for p in self.encoder.parameters())

    def _encode_sentence(self, batch: dict, device: torch.device) -> torch.Tensor:
        if isinstance(self.encoder, BiLSTMTextEncoder):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            out = self.encoder(input_ids, attention_mask)
        else:
            tokenized = self.encoder.tokenize(batch["captions"], device)
            out = self.encoder(tokenized["input_ids"], tokenized["attention_mask"])
        return out.sentence

    def encode(self, batch: dict, device: torch.device) -> torch.Tensor:
        """Return projected embeddings (B, projection_dim)."""
        if self.encoder_frozen():
            # Keep frozen transformers in eval (MPS rejects SDPA attention dropout in train mode).
            self.encoder.eval()
            with torch.no_grad():
                sentence = self._encode_sentence(batch, device)
        else:
            sentence = self._encode_sentence(batch, device)
        z = self.projection(sentence)
        if self.normalize_output:
            z = l2_normalize(z)
        return z

    def forward(self, batch: dict, device: torch.device) -> TextEncoderOutput:
        if isinstance(self.encoder, BiLSTMTextEncoder):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            return self.encoder(input_ids, attention_mask)
        tokenized = self.encoder.tokenize(batch["captions"], device)
        return self.encoder(tokenized["input_ids"], tokenized["attention_mask"])
