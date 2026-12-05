from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from src.encoders.base import PoolingMode, TextEncoderOutput, masked_mean_pool


class RobertaTextEncoder(nn.Module):
    """RoBERTa-base contextual encoder with frozen weights by default."""

    MODEL_ID = "roberta-base"

    def __init__(
        self,
        pooling: Literal["masked_mean", "cls"] = "masked_mean",
        freeze: bool = True,
        max_length: int = 64,
    ) -> None:
        super().__init__()
        self.pooling = PoolingMode(pooling)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_ID)
        self.backbone = AutoModel.from_pretrained(self.MODEL_ID)
        self.output_dim = self.backbone.config.hidden_size
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def tokenize(self, captions: list[str], device: torch.device) -> dict[str, torch.Tensor]:
        batch = self.tokenizer(
            captions,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {k: v.to(device) for k, v in batch.items()}

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> TextEncoderOutput:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        if self.pooling == PoolingMode.CLS:
            # RoBERTa uses <s> as first token (similar role to CLS)
            sentence = hidden[:, 0, :]
        else:
            sentence = masked_mean_pool(hidden, attention_mask)
        return TextEncoderOutput(
            token_hidden=hidden,
            sentence=sentence,
            attention_mask=attention_mask,
        )
