from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.metrics import (
    compute_pairwise_similarities,
    evaluate_retrieval,
    summarize_metrics,
)


def run_representation_comparison(
    embeddings: np.ndarray,
    image_ids: list[str],
    output_dir: Path,
    encoder_name: str,
    split_name: str = "test",
) -> dict[str, Any]:
    """
    Experiment A: pairwise similarity stats + self-retrieval on the same embedding set.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    pairwise = compute_pairwise_similarities(embeddings, image_ids)
    retrieval = evaluate_retrieval(
        embeddings,
        embeddings,
        image_ids,
        image_ids,
    )
    summary = summarize_metrics(pairwise, retrieval)
    summary["encoder"] = encoder_name
    summary["split"] = split_name

    out_path = output_dir / f"exp_a_{encoder_name}_{split_name}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save raw pairwise samples for plotting (subsample if huge)
    max_pts = 50_000
    pos = pairwise["positive"]
    neg = pairwise["negative"]
    if pos.size > max_pts:
        rng = np.random.default_rng(42)
        pos = pos[rng.choice(pos.size, max_pts, replace=False)]
    if neg.size > max_pts:
        rng = np.random.default_rng(43)
        neg = neg[rng.choice(neg.size, max_pts, replace=False)]
    np.savez(
        output_dir / f"exp_a_pairwise_{encoder_name}.npz",
        positive=pos,
        negative=neg,
    )
    return summary
