from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


class PoolingMode(str, Enum):
    MASKED_MEAN = "masked_mean"
    CLS = "cls"


@dataclass
class TextEncoderOutput:
    token_hidden: torch.Tensor | None  # (B, T, H)
    sentence: torch.Tensor  # (B, H)
    attention_mask: torch.Tensor | None  # (B, T)


def masked_mean_pool(
    hidden: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Mean-pool token states with padding mask."""
    mask = attention_mask.unsqueeze(-1).type_as(hidden)
    summed = (hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return summed / denom


class ProjectionHead(nn.Module):
    """Shared 256-d projection used across encoders."""

    def __init__(self, input_dim: int, output_dim: int = 256) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    return F.normalize(x, p=2, dim=dim, eps=eps)


PoolingName = Literal["masked_mean", "cls"]
