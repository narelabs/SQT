"""Smoke tests for SQT models."""

import torch

from sqt import LMConfig, BaselineLM, SQTLM


def test_baseline_forward():
    cfg = LMConfig(vocab_size=64, d_model=32, n_heads=2, n_layers=2,
                   d_ff=64, max_seq_len=32)
    m = BaselineLM(cfg)
    x = torch.randint(0, 64, (2, 16))
    logits = m(x)
    assert logits.shape == (2, 16, 64)


def test_sqt_forward_and_param_diff():
    cfg = LMConfig(vocab_size=64, d_model=32, n_heads=2, n_layers=2,
                   d_ff=64, max_seq_len=32)
    base = BaselineLM(cfg)
    sqt = SQTLM(cfg)
    x = torch.randint(0, 64, (2, 16))
    out_b = base(x)
    out_s = sqt(x)
    assert out_b.shape == out_s.shape
    # Different parameter sets produce different outputs.
    assert not torch.allclose(out_b, out_s)


def test_sqt_grad_flow():
    cfg = LMConfig(vocab_size=64, d_model=32, n_heads=2, n_layers=1,
                   d_ff=64, max_seq_len=32)
    sqt = SQTLM(cfg)
    x = torch.randint(0, 64, (2, 8))
    out = sqt(x).sum()
    out.backward()
    # The Q-table parameter must receive gradient.
    q_table = sqt.blocks[0].q_table
    assert q_table.grad is not None
    assert torch.isfinite(q_table.grad).all()
