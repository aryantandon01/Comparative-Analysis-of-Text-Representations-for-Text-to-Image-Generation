#!/usr/bin/env python3
"""Regenerate tables and figures from saved experiment outputs."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

import numpy as np

from src.visualization.figures import (
    plot_nearest_neighbors,
    plot_pca,
    plot_similarity_distributions,
    write_comparison_table,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    fig_dir = args.outputs / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    json_paths = list(args.outputs.glob("experiment_*/exp_*_*.json"))
    if json_paths:
        write_comparison_table(json_paths, fig_dir / "model_comparison.csv")

    for npz in args.outputs.glob("experiment_*/exp_a_pairwise_*.npz"):
        name = npz.stem.replace("exp_a_pairwise_", "")
        plot_similarity_distributions(
            npz,
            fig_dir / f"similarity_{name}.png",
            title=f"Cosine similarities ({name})",
        )

    for npy in args.outputs.glob("experiment_*/embeddings_*_test.npy"):
        stem = npy.stem
        meta_path = npy.with_suffix(".meta.json")
        if not meta_path.is_file():
            continue
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        emb = np.load(npy)
        plot_pca(emb, meta["image_ids"], fig_dir / f"pca_{stem}.png", title=f"PCA — {stem}")
        plot_nearest_neighbors(
            emb,
            meta["captions"],
            meta["image_ids"],
            fig_dir / f"nn_{stem}.txt",
            query_index=0,
            k=5,
        )

    print(f"Figures written to {fig_dir}")


if __name__ == "__main__":
    main()
