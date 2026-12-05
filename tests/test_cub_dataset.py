from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.datasets.cub import CUBCaptionDataset, collate_caption_batch
from src.datasets.tokenization import WhitespaceTokenizer, build_vocab, normalize_caption


FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "cub_mini"


def _tokenizer_from_manifest() -> WhitespaceTokenizer:
    import json
    from collections import Counter

    counter: Counter = Counter()
    with (FIXTURE_ROOT / "manifest.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            counter.update(normalize_caption(rec["caption"]).split())
    return WhitespaceTokenizer(build_vocab(counter, min_freq=1))


def test_dataset_length_and_split_filter():
    tok = _tokenizer_from_manifest()
    train = CUBCaptionDataset(FIXTURE_ROOT, "train", tokenizer=tok, encoder_type="bilstm")
    test = CUBCaptionDataset(FIXTURE_ROOT, "test", tokenizer=tok, encoder_type="bilstm")
    assert len(train) == 4
    assert len(test) == 2
    assert all(item["split"] == "train" for item in train)
    assert {item["image_id"] for item in test} == {"img_003"}


def test_no_split_leakage_in_ids():
    train_ids = {
        line.strip()
        for line in (FIXTURE_ROOT / "splits" / "train_images.txt").read_text().splitlines()
        if line.strip()
    }
    test_ids = {
        line.strip()
        for line in (FIXTURE_ROOT / "splits" / "test_images.txt").read_text().splitlines()
        if line.strip()
    }
    assert train_ids.isdisjoint(test_ids)


def test_padding_and_mask_shapes():
    tok = _tokenizer_from_manifest()
    ds = CUBCaptionDataset(
        FIXTURE_ROOT, "test", tokenizer=tok, max_length=12, encoder_type="bilstm"
    )
    batch = collate_caption_batch([ds[0], ds[1]], encoder_type="bilstm", pad_token_id=tok.pad_id)
    assert batch["input_ids"].shape[0] == 2
    assert batch["attention_mask"].shape == batch["input_ids"].shape
    assert batch["input_ids"].dtype == torch.long
    # padding present when max_length > tokens
    assert batch["attention_mask"].sum(dim=1).min() >= 1


def test_transformer_collate_raw_captions():
    ds = CUBCaptionDataset(FIXTURE_ROOT, "test", encoder_type="transformer")
    batch = collate_caption_batch([ds[0], ds[1]], encoder_type="transformer")
    assert "captions" in batch
    assert len(batch["captions"]) == 2
    assert "input_ids" not in batch


def test_missing_split_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        CUBCaptionDataset(tmp_path, "train")
