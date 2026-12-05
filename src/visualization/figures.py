from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def plot_similarity_distributions(
    npz_path: Path,
    output_path: Path,
    title: str = "Cosine similarity distributions",
) -> None:
    data = np.load(npz_path)
    pos, neg = data["positive"], data["negative"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(neg, bins=60, alpha=0.6, label="Different image", density=True)
    ax.hist(pos, bins=60, alpha=0.6, label="Same image", density=True)
    ax.set_xlabel("Cosine similarity")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_pca(
    embeddings: np.ndarray,
    image_ids: list[str],
    output_path: Path,
    max_points: int = 2000,
    title: str = "PCA of caption embeddings",
) -> None:
    if embeddings.shape[0] > max_points:
        rng = np.random.default_rng(0)
        idx = rng.choice(embeddings.shape[0], max_points, replace=False)
        embeddings = embeddings[idx]
        image_ids = [image_ids[i] for i in idx]

    pca = PCA(n_components=2, random_state=42)
    xy = pca.fit_transform(embeddings)
    # color by unique image id (hash)
    colors = [hash(i) % 10007 for i in image_ids]
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=colors, s=8, cmap="tab20", alpha=0.7)
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_nearest_neighbors(
    embeddings: np.ndarray,
    captions: list[str],
    image_ids: list[str],
    output_path: Path,
    query_index: int = 0,
    k: int = 5,
) -> list[dict[str, Any]]:
    """Write a text report of k nearest captions by cosine similarity."""
    x = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
    sim = x @ x[query_index]
    order = np.argsort(-sim)
    neighbors: list[dict[str, Any]] = []
    lines = [
        f"Query [{query_index}]: {captions[query_index]}",
        f"Image ID: {image_ids[query_index]}",
        "",
    ]
    for rank, j in enumerate(order[1 : k + 1], start=1):
        neighbors.append(
            {
                "rank": rank,
                "index": int(j),
                "similarity": float(sim[j]),
                "image_id": image_ids[j],
                "caption": captions[j],
                "same_image": image_ids[j] == image_ids[query_index],
            }
        )
        tag = "POS" if neighbors[-1]["same_image"] else "neg"
        lines.append(
            f"{rank}. ({tag}) sim={sim[j]:.4f} | {image_ids[j]} | {captions[j]}"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return neighbors


def write_comparison_table(
    metric_json_paths: list[Path],
    output_csv: Path,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in metric_json_paths:
        with path.open("r", encoding="utf-8") as f:
            rows.append(json.load(f))
    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df
