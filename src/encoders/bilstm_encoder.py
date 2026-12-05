from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from src.encoders.base import TextEncoderOutput, masked_mean_pool


class GloVeEmbedding(nn.Module):
    """Load GloVe vectors into an embedding table (OOV → trainable or zero)."""

    def __init__(
        self,
        word2idx: dict[str, int],
        glove_path: Path | None,
        embedding_dim: int = 300,
        trainable: bool = False,
    ) -> None:
        super().__init__()
        vocab_size = len(word2idx)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=word2idx.get("<pad>", 0))
        nn.init.uniform_(self.embedding.weight, -0.05, 0.05)

        if glove_path is not None and glove_path.is_file():
            self._load_glove(word2idx, glove_path, embedding_dim)

        if not trainable:
            self.embedding.weight.requires_grad = False

    def _load_glove(self, word2idx: dict[str, int], path: Path, dim: int) -> None:
        found = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip().split(" ")
                if len(parts) < dim + 1:
                    continue
                word = parts[0]
                if word not in word2idx:
                    continue
                vec = torch.tensor([float(x) for x in parts[1 : dim + 1]])
                self.embedding.weight.data[word2idx[word]] = vec
                found += 1
        if found == 0:
            raise ValueError(f"No GloVe vectors matched vocabulary from {path}")

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(input_ids)


class BiLSTMTextEncoder(nn.Module):
    """
    AttnGAN-style bidirectional LSTM over GloVe word embeddings.

    Returns word-level hidden states and a sentence vector (masked mean over BiLSTM outputs).
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 300,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.0,
        glove_path: Path | None = None,
        word2idx: dict[str, int] | None = None,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        if word2idx is not None:
            self.embed = GloVeEmbedding(word2idx, glove_path, embedding_dim)
        else:
            self.embed = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_dim = hidden_dim * 2

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> TextEncoderOutput:
        emb = self.embed(input_ids)
        hidden, _ = self.lstm(emb)
        sentence = masked_mean_pool(hidden, attention_mask)
        return TextEncoderOutput(
            token_hidden=hidden,
            sentence=sentence,
            attention_mask=attention_mask,
        )
