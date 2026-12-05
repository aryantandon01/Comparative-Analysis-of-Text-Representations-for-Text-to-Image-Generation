from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Literal

import torch
from torch.utils.data import Dataset

from src.datasets.tokenization import WhitespaceTokenizer, encode_caption, pad_batch


@dataclass(frozen=True)
class CaptionRecord:
    """Single caption with image identity metadata."""

    image_id: str
    image_path: str
    class_id: int
    split: Literal["train", "test"]
    caption_index: int
    caption: str


def _read_split_file(path: Path) -> set[str]:
    ids: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                ids.add(line)
    return ids


def _load_index_json(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("captions_index.json must be a JSON list of records.")
    return data


def _iter_from_layout(root: Path, split: str) -> Iterator[CaptionRecord]:
    """Load from ``manifest.jsonl`` (one record per caption)."""
    manifest = root / "manifest.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Expected {manifest}. See scripts/prepare_cub_index.py to build it."
        )
    with manifest.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["split"] != split:
                continue
            yield CaptionRecord(
                image_id=rec["image_id"],
                image_path=rec["image_path"],
                class_id=int(rec["class_id"]),
                split=split,
                caption_index=int(rec["caption_index"]),
                caption=rec["caption"],
            )


class CUBCaptionDataset(Dataset):
    """
    CUB-200-2011 captions with official train/test partition.

    Data layout (under ``data_root``):

    - ``splits/train_images.txt`` / ``splits/test_images.txt``: image IDs (no extension)
    - ``manifest.jsonl``: one JSON object per caption (built by prepare script)
    - ``images/``: CUB image tree (paths stored in manifest)

    Leakage-free partitioning: records are filtered by split at load time; no image
    appears in both splits.
    """

    def __init__(
        self,
        data_root: str | Path,
        split: Literal["train", "test"],
        tokenizer: WhitespaceTokenizer | None = None,
        max_length: int = 32,
        encoder_type: Literal["bilstm", "transformer"] = "transformer",
        max_samples: int | None = None,
        transform: Callable[[CaptionRecord], CaptionRecord] | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.split = split
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.encoder_type = encoder_type
        self.transform = transform

        split_ids_path = self.data_root / "splits" / f"{split}_images.txt"
        if not split_ids_path.is_file():
            raise FileNotFoundError(f"Missing split file: {split_ids_path}")

        allowed_ids = _read_split_file(split_ids_path)
        records = [r for r in _iter_from_layout(self.data_root, split) if r.image_id in allowed_ids]

        # Assert no cross-split leakage in manifest for this image_id set
        other = "test" if split == "train" else "train"
        other_ids = _read_split_file(self.data_root / "splits" / f"{other}_images.txt")
        if allowed_ids & other_ids:
            raise ValueError("Train and test image ID sets overlap — partition is not leakage-free.")

        if max_samples is not None:
            records = records[:max_samples]

        self.records = records
        if transform:
            self.records = [transform(r) for r in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        out: dict = {
            "image_id": rec.image_id,
            "image_path": rec.image_path,
            "class_id": rec.class_id,
            "split": rec.split,
            "caption_index": rec.caption_index,
            "caption": rec.caption,
        }
        if self.tokenizer is not None and self.encoder_type == "bilstm":
            encoded = encode_caption(rec.caption, self.tokenizer, self.max_length)
            out.update(encoded)
        return out


def collate_caption_batch(
    batch: list[dict],
    *,
    encoder_type: Literal["bilstm", "transformer"] = "transformer",
    pad_token_id: int = 0,
) -> dict:
    """Batch captions; BiLSTM uses pre-tokenized ids, transformers use raw strings."""
    image_ids = [b["image_id"] for b in batch]
    class_ids = torch.tensor([b["class_id"] for b in batch], dtype=torch.long)
    captions = [b["caption"] for b in batch]

    out: dict = {
        "image_ids": image_ids,
        "class_ids": class_ids,
        "captions": captions,
    }

    if encoder_type == "bilstm":
        input_ids, attention_mask = pad_batch(
            [b["input_ids"] for b in batch],
            [b["attention_mask"] for b in batch],
            pad_token_id=pad_token_id,
        )
        out["input_ids"] = input_ids
        out["attention_mask"] = attention_mask

    return out


def load_vocab_from_glove(glove_path: Path, min_freq: int = 2) -> dict[str, int]:
    """Optional: build word index from GloVe vocab file (first column is token)."""
    from src.datasets.tokenization import build_vocab

    tokens: list[str] = []
    with glove_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            if parts:
                tokens.append(parts[0])
    # GloVe file is unique words; assign freqs=1
    word2idx = build_vocab(tokens, min_freq=min_freq)
    return word2idx
