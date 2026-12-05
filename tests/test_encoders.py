from __future__ import annotations

import torch

from src.datasets.tokenization import WhitespaceTokenizer, build_vocab
from src.encoders.bilstm_encoder import BiLSTMTextEncoder
from src.encoders.base import masked_mean_pool


def test_bilstm_output_dims():
    word2idx = build_vocab(["a", "b", "c", "a", "b"], min_freq=1)
    tok = WhitespaceTokenizer(word2idx)
    model = BiLSTMTextEncoder(vocab_size=len(word2idx), word2idx=word2idx, hidden_dim=8)
    ids, mask = tok.encode("a b c", max_length=6)
    input_ids = torch.tensor([ids])
    attention_mask = torch.tensor([mask])
    out = model(input_ids, attention_mask)
    assert out.token_hidden is not None
    assert out.token_hidden.shape == (1, 6, 16)  # bidirectional 8*2
    assert out.sentence.shape == (1, 16)


def test_masked_mean_respects_padding():
    hidden = torch.tensor([[[1.0, 0.0], [2.0, 0.0], [9.0, 9.0]]])
    mask = torch.tensor([[1, 1, 0]])
    pooled = masked_mean_pool(hidden, mask)
    assert torch.allclose(pooled, torch.tensor([[1.5, 0.0]]))
