from __future__ import annotations

import numpy as np

from src.evaluation.metrics import compute_pairwise_similarities, evaluate_retrieval


def test_pairwise_positive_higher_than_negative_on_toy_data():
    # Two captions for image A, one for image B
    emb = np.array(
        [
            [1.0, 0.0],
            [0.95, 0.1],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    image_ids = ["A", "A", "B"]
    stats = compute_pairwise_similarities(emb, image_ids)
    assert stats["positive"].size == 1
    assert stats["negative"].size == 2
    assert stats["positive"].mean() > stats["negative"].mean()


def test_retrieval_recall_at_one():
    emb = np.eye(3)
    image_ids = ["x", "x", "y"]
    m = evaluate_retrieval(emb, emb, image_ids, image_ids, ks=(1, 5))
    assert m["recall@1"] == 1.0
