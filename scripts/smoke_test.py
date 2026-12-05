#!/usr/bin/env python3
"""End-to-end smoke test on synthetic fixture data (no pretrained downloads)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from src.datasets.cub import CUBCaptionDataset, collate_caption_batch
from src.datasets.tokenization import WhitespaceTokenizer, build_vocab
from src.encoders.bilstm_encoder import BiLSTMTextEncoder
from src.evaluation.representation import run_representation_comparison
from src.models.text_encoder_pipeline import TextEncoderPipeline
from src.training.contrastive import train_projection
from src.training.extract import extract_and_cache_embeddings
from src.utils.device import get_device
from src.utils.repro import set_seed


def main() -> None:
    set_seed(0)
    root = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "cub_mini"
    device = get_device("cpu")

    # Build vocab from manifest
    import json
    from collections import Counter

    from src.datasets.tokenization import normalize_caption

    counter: Counter = Counter()
    with (root / "manifest.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            counter.update(normalize_caption(rec["caption"]).split())
    word2idx = build_vocab(counter, min_freq=1)
    tokenizer = WhitespaceTokenizer(word2idx)

    ds = CUBCaptionDataset(
        root, split="test", tokenizer=tokenizer, max_length=16, encoder_type="bilstm"
    )
    loader = DataLoader(
        ds,
        batch_size=4,
        collate_fn=lambda b: collate_caption_batch(b, encoder_type="bilstm"),
    )

    enc = BiLSTMTextEncoder(
        vocab_size=len(word2idx), word2idx=word2idx, hidden_dim=32, embedding_dim=16
    )
    pipeline = TextEncoderPipeline(enc, projection_dim=32)
    train_projection(pipeline, loader, epochs=2, device=device, temperature=0.1)

    cache = root / "cache_smoke"
    extract_and_cache_embeddings(pipeline, loader, device, cache)
    import numpy as np

    emb = np.load(cache.with_suffix(".npy"))
    with cache.with_suffix(".meta.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    summary = run_representation_comparison(emb, meta["image_ids"], root / "metrics", "bilstm_smoke")
    assert emb.shape[0] == len(ds)
    assert "positive_cosine_mean" in summary
    print("smoke_test OK", summary)


if __name__ == "__main__":
    main()
