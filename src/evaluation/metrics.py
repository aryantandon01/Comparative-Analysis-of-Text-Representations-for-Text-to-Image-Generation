from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def cosine_similarity_matrix(emb: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(emb).float()
    x = F.normalize(x, dim=1)
    return (x @ x.T).numpy()


def compute_pairwise_similarities(
    embeddings: np.ndarray,
    image_ids: list[str],
) -> dict[str, np.ndarray]:
    """Return cosine similarities for same-image vs different-image pairs."""
    sim = cosine_similarity_matrix(embeddings)
    pos: list[float] = []
    neg: list[float] = []
    n = len(image_ids)
    for i in range(n):
        for j in range(i + 1, n):
            if image_ids[i] == image_ids[j]:
                pos.append(sim[i, j])
            else:
                neg.append(sim[i, j])
    return {
        "positive": np.array(pos, dtype=np.float64),
        "negative": np.array(neg, dtype=np.float64),
    }


def evaluate_retrieval(
    query_emb: np.ndarray,
    gallery_emb: np.ndarray,
    query_image_ids: list[str],
    gallery_image_ids: list[str],
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    """
    Caption-to-caption retrieval: for each query, rank gallery by cosine similarity.
    Success if any of top-k gallery items shares the query image_id.
    """
    q = torch.from_numpy(query_emb).float()
    g = torch.from_numpy(gallery_emb).float()
    q = F.normalize(q, dim=1)
    g = F.normalize(g, dim=1)
    sim = q @ g.T  # (Q, G)
    ranks: list[int] = []
    hits = {k: 0 for k in ks}
    n = sim.size(0)

    gallery_by_image: dict[str, list[int]] = defaultdict(list)
    for idx, iid in enumerate(gallery_image_ids):
        gallery_by_image[iid].append(idx)

    for qi in range(n):
        target = query_image_ids[qi]
        scores = sim[qi]
        order = torch.argsort(scores, descending=True).tolist()
        # find rank of first matching gallery caption (different index allowed)
        rank = None
        for r, gi in enumerate(order, start=1):
            if gallery_image_ids[gi] == target:
                rank = r
                break
        if rank is None:
            rank = len(order) + 1
        ranks.append(rank)
        for k in ks:
            top_k = order[:k]
            if any(gallery_image_ids[gi] == target for gi in top_k):
                hits[k] += 1

    ranks_arr = np.array(ranks, dtype=np.float64)
    metrics: dict[str, float] = {
        "mean_rank": float(ranks_arr.mean()),
        "mrr": float((1.0 / ranks_arr).mean()),
    }
    for k in ks:
        metrics[f"recall@{k}"] = hits[k] / n
    return metrics


def summarize_metrics(
    pairwise: dict[str, np.ndarray],
    retrieval: dict[str, float],
) -> dict[str, Any]:
    return {
        "positive_cosine_mean": float(pairwise["positive"].mean())
        if pairwise["positive"].size
        else float("nan"),
        "negative_cosine_mean": float(pairwise["negative"].mean())
        if pairwise["negative"].size
        else float("nan"),
        "positive_cosine_std": float(pairwise["positive"].std())
        if pairwise["positive"].size
        else float("nan"),
        "negative_cosine_std": float(pairwise["negative"].std())
        if pairwise["negative"].size
        else float("nan"),
        **retrieval,
    }
