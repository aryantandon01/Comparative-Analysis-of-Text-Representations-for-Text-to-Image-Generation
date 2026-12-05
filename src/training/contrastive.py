from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.text_encoder_pipeline import TextEncoderPipeline
from src.utils.device import get_device
from src.utils.repro import set_seed


class SupervisedContrastiveLoss(nn.Module):
    """
    Supervised contrastive loss (NT-Xent-style) with image-ID positives.

    Captions sharing the same ``image_id`` are positives; all other in-batch
    captions are treated as negatives. This is a simplifying assumption: captions
    from different images may still be semantically similar (e.g., same species).
    """

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings: torch.Tensor, image_ids: list[str]) -> torch.Tensor:
        """
        Args:
            embeddings: (N, D) L2-normalized projected vectors
            image_ids: length N
        """
        device = embeddings.device
        n = embeddings.size(0)
        sim = torch.matmul(embeddings, embeddings.T) / self.temperature

        # Mask out self-contrast
        logits_mask = torch.ones((n, n), device=device, dtype=torch.bool)
        logits_mask.fill_diagonal_(False)

        labels_match = torch.zeros((n, n), device=device)
        for i, a in enumerate(image_ids):
            for j, b in enumerate(image_ids):
                if a == b and i != j:
                    labels_match[i, j] = 1.0

        # For each anchor, classify which positions are positives
        exp_sim = torch.exp(sim) * logits_mask.float()
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)

        # Mean log-prob over positive pairs per anchor
        pos_mask = labels_match * logits_mask.float()
        pos_count = pos_mask.sum(dim=1)
        loss_per_row = -(log_prob * pos_mask).sum(dim=1) / pos_count.clamp(min=1.0)
        valid = pos_count > 0
        if valid.sum() == 0:
            return embeddings.sum() * 0.0
        return loss_per_row[valid].mean()


def train_projection(
    pipeline: TextEncoderPipeline,
    train_loader: DataLoader,
    *,
    epochs: int = 5,
    lr: float = 1e-3,
    device: torch.device | None = None,
    checkpoint_path: Path | None = None,
    temperature: float = 0.07,
) -> dict[str, Any]:
    """Train only the projection head; backbone stays frozen."""
    device = device or get_device()
    pipeline.to(device)
    loss_fn = SupervisedContrastiveLoss(temperature=temperature)

    params = [p for p in pipeline.projection.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=lr)

    history: dict[str, list[float]] = {"loss": []}
    pipeline.projection.train()
    pipeline.encoder.eval()
    for _ in range(epochs):
        epoch_loss = 0.0
        steps = 0
        for batch in tqdm(train_loader, desc="contrastive-train", leave=False):
            image_ids = batch["image_ids"]
            emb = pipeline.encode(batch, device)
            loss = loss_fn(emb, image_ids)
            optim.zero_grad()
            loss.backward()
            optim.step()
            epoch_loss += loss.item()
            steps += 1
        history["loss"].append(epoch_loss / max(steps, 1))

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "projection": pipeline.projection.state_dict(),
                "history": history,
            },
            checkpoint_path,
        )
    return history
