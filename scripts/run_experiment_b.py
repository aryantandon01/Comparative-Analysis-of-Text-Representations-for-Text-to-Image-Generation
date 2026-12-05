#!/usr/bin/env python3
"""Experiment B: supervised contrastive training of projection heads."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

import numpy as np
from torch.utils.data import DataLoader

from src.datasets.cub import CUBCaptionDataset, collate_caption_batch
from src.datasets.tokenization import WhitespaceTokenizer
from src.evaluation.representation import run_representation_comparison
from src.models.text_encoder_pipeline import TextEncoderPipeline, build_encoder
from src.training.contrastive import train_projection
from src.training.extract import extract_and_cache_embeddings
from src.utils.config import load_config, save_config
from src.utils.device import get_device
from src.utils.repro import record_environment, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    p.add_argument("--encoder", choices=["bilstm", "albert", "roberta"], required=True)
    p.add_argument("--vocab", type=Path, default=None)
    p.add_argument("--max-samples", type=int, default=None)
    return p.parse_args()


def load_vocab(path: Path) -> dict[str, int]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"))
    out_dir = Path(cfg["outputs"]["dir"]) / "experiment_b"
    ckpt_dir = Path(cfg["outputs"]["checkpoints"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")
    record_environment(out_dir)

    enc_type = "bilstm" if args.encoder == "bilstm" else "transformer"
    tokenizer = None
    enc_cfg: dict = {}
    if args.encoder == "bilstm":
        if args.vocab is None:
            raise SystemExit("--vocab required for bilstm.")
        word2idx = load_vocab(args.vocab)
        tokenizer = WhitespaceTokenizer(word2idx)
        enc_cfg = {
            "vocab_size": len(word2idx),
            "word2idx": word2idx,
            "glove_path": cfg["bilstm"].get("glove_path"),
            **cfg["bilstm"],
        }
    else:
        enc_cfg = {
            "pooling": cfg.get("pooling", "masked_mean"),
            **cfg["transformers"],
            "max_length": cfg["data"]["max_length_transformer"],
        }

    def make_loader(split: str) -> DataLoader:
        ds = CUBCaptionDataset(
            cfg["data"]["root"],
            split=split,
            tokenizer=tokenizer,
            max_length=cfg["data"]["max_length_bilstm"],
            encoder_type=enc_type,
            max_samples=args.max_samples,
        )

        def collate(batch):
            return collate_caption_batch(
                batch,
                encoder_type=enc_type,
                pad_token_id=tokenizer.pad_id if tokenizer else 0,
            )

        return DataLoader(
            ds,
            batch_size=cfg["data"]["batch_size"],
            shuffle=(split == "train"),
            collate_fn=collate,
            num_workers=cfg["data"]["num_workers"],
        )

    encoder = build_encoder(args.encoder, enc_cfg)
    pipeline = TextEncoderPipeline(encoder, projection_dim=cfg["projection_dim"])
    train_loader = make_loader("train")
    ckpt = ckpt_dir / f"{args.encoder}_projection.pt"
    history = train_projection(
        pipeline,
        train_loader,
        epochs=cfg["training"]["epochs"],
        lr=cfg["training"]["lr"],
        device=device,
        checkpoint_path=ckpt,
        temperature=cfg["training"]["temperature"],
    )
    with (out_dir / f"train_history_{args.encoder}.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    test_loader = make_loader("test")
    cache = out_dir / f"embeddings_{args.encoder}_test"
    extract_and_cache_embeddings(pipeline, test_loader, device, cache)
    emb = np.load(cache.with_suffix(".npy"))
    with cache.with_suffix(".meta.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    summary = run_representation_comparison(emb, meta["image_ids"], out_dir, args.encoder, "test")
    summary["experiment"] = "B_contrastive"
    with (out_dir / f"exp_b_{args.encoder}_test.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(summary)


if __name__ == "__main__":
    main()
