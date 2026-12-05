from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.text_encoder_pipeline import TextEncoderPipeline


@torch.no_grad()
def extract_and_cache_embeddings(
    pipeline: TextEncoderPipeline,
    loader: DataLoader,
    device: torch.device,
    cache_path: Path,
    *,
    use_projection: bool = True,
) -> Path:
    """Run encoder on dataloader and cache embeddings + metadata to disk."""
    pipeline.eval()
    pipeline.to(device)

    all_emb: list[np.ndarray] = []
    image_ids: list[str] = []
    captions: list[str] = []
    class_ids: list[int] = []

    for batch in tqdm(loader, desc="extract", leave=False):
        if use_projection:
            z = pipeline.encode(batch, device)
        else:
            out = pipeline.forward(batch, device)
            z = out.sentence
        all_emb.append(z.cpu().numpy())
        image_ids.extend(batch["image_ids"])
        captions.extend(batch["captions"])
        class_ids.extend(batch["class_ids"].tolist())

    matrix = np.concatenate(all_emb, axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path.with_suffix(".npy"), matrix)
    meta = {
        "image_ids": image_ids,
        "captions": captions,
        "class_ids": class_ids,
        "shape": list(matrix.shape),
    }
    with cache_path.with_suffix(".meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return cache_path
