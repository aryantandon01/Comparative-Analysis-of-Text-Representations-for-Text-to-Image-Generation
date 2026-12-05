#!/usr/bin/env python3
"""Build BiLSTM vocabulary JSON from manifest.jsonl."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from collections import Counter

from src.datasets.tokenization import WhitespaceTokenizer, build_vocab, normalize_caption


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-freq", type=int, default=2)
    args = p.parse_args()

    counter: Counter = Counter()
    with args.manifest.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            counter.update(normalize_caption(rec["caption"]).split())

    word2idx = build_vocab(counter, min_freq=args.min_freq)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(word2idx, f, indent=2)
    print(f"Vocabulary size: {len(word2idx)} -> {args.out}")


if __name__ == "__main__":
    main()
