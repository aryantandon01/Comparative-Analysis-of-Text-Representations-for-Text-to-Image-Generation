from __future__ import annotations

import re
from collections import Counter

import torch


PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def normalize_caption(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class WhitespaceTokenizer:
    """Simple word tokenizer for BiLSTM + GloVe baseline."""

    def __init__(self, word2idx: dict[str, int], unk_token: str = UNK_TOKEN) -> None:
        self.word2idx = word2idx
        self.unk_token = unk_token
        self.unk_id = word2idx.get(unk_token, 1)
        self.pad_id = word2idx.get(PAD_TOKEN, 0)

    def tokenize(self, text: str) -> list[str]:
        return normalize_caption(text).split()

    def encode(self, text: str, max_length: int) -> tuple[list[int], list[int]]:
        tokens = self.tokenize(text)[:max_length]
        ids = [self.word2idx.get(t, self.unk_id) for t in tokens]
        mask = [1] * len(ids)
        pad_len = max_length - len(ids)
        if pad_len > 0:
            ids.extend([self.pad_id] * pad_len)
            mask.extend([0] * pad_len)
        return ids, mask


def build_vocab(
    token_iter: list[str] | Counter,
    min_freq: int = 2,
    extra_tokens: tuple[str, ...] = (PAD_TOKEN, UNK_TOKEN),
) -> dict[str, int]:
    if isinstance(token_iter, Counter):
        counts = token_iter
    else:
        counts = Counter(token_iter)
    vocab: dict[str, int] = {}
    for tok in extra_tokens:
        vocab[tok] = len(vocab)
    for word, freq in counts.most_common():
        if word in vocab:
            continue
        if freq < min_freq:
            continue
        vocab[word] = len(vocab)
    return vocab


def encode_caption(caption: str, tokenizer: WhitespaceTokenizer, max_length: int) -> dict:
    ids, mask = tokenizer.encode(caption, max_length)
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.long),
    }


def pad_batch(
    input_ids_list: list[torch.Tensor],
    mask_list: list[torch.Tensor],
    pad_token_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(t.size(0) for t in input_ids_list)
    batch_ids = []
    batch_masks = []
    for ids, mask in zip(input_ids_list, mask_list):
        pad_amt = max_len - ids.size(0)
        if pad_amt > 0:
            ids = torch.cat([ids, torch.full((pad_amt,), pad_token_id, dtype=torch.long)])
            mask = torch.cat([mask, torch.zeros(pad_amt, dtype=torch.long)])
        batch_ids.append(ids)
        batch_masks.append(mask)
    return torch.stack(batch_ids), torch.stack(batch_masks)
