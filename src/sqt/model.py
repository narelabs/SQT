"""Baseline Transformer and SQT (Static-Q Transformer).

Both models share the same body: token + position embeddings, N
pre-norm blocks, a final norm, and a tied LM head. They differ only
in the attention layer:

* ``BaselineLM`` uses standard ``Q = W_q(x), K = W_k(x), V = W_v(x)``.
* ``SQTLM`` uses a learnable table ``Q[t, h, d]`` indexed by absolute
  position; ``K`` and ``V`` remain content projections.

The point of the package is to compare the two head-to-head at
matched parameter budgets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class LMConfig:
    vocab_size: int = 256
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    max_seq_len: int = 256
    dropout: float = 0.0


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


class _BlockBase(nn.Module):
    """Pre-norm block; subclasses implement ``_compute_q``."""

    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.cfg = cfg
        self.head_dim = cfg.d_model // cfg.n_heads

        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Linear(cfg.d_ff, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

    # Subclasses produce per-head Q of shape (B, n_heads, T, head_dim).
    def _compute_q(self, h: Tensor) -> Tensor:  # noqa: D401 - imperative API
        raise NotImplementedError

    def _split(self, x: Tensor) -> Tensor:
        B, T, D = x.shape
        return x.view(B, T, self.cfg.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: Tensor, attn_mask: Tensor) -> Tensor:
        h = self.norm1(x)
        q = self._compute_q(h)
        k = self._split(self.k_proj(h))
        v = self._split(self.v_proj(h))
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn = attn.transpose(1, 2).contiguous().view(*x.shape)
        x = x + self.o_proj(attn)
        return x + self.mlp(self.norm2(x))


class _BaselineBlock(_BlockBase):
    def __init__(self, cfg: LMConfig):
        super().__init__(cfg)
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def _compute_q(self, h: Tensor) -> Tensor:
        return self._split(self.q_proj(h))


class _SQTBlock(_BlockBase):
    """Block where Q is a learnable table indexed by position."""

    def __init__(self, cfg: LMConfig):
        super().__init__(cfg)
        # (max_seq_len, n_heads, head_dim). Initialised small so it
        # does not dominate scaled dot-product scores at start.
        self.q_table = nn.Parameter(
            torch.randn(cfg.max_seq_len, cfg.n_heads, self.head_dim) * 0.02
        )

    def _compute_q(self, h: Tensor) -> Tensor:
        B, T, _ = h.shape
        # (1, n_heads, T, head_dim) broadcast to batch.
        q = self.q_table[:T].permute(1, 0, 2).unsqueeze(0)
        return q.expand(B, -1, -1, -1)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class _LMBase(nn.Module):
    block_cls: type[_BlockBase]

    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(
            [self.block_cls(cfg) for _ in range(cfg.n_layers)]
        )
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

    def forward(self, idx: Tensor) -> Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        causal = torch.triu(
            torch.ones(T, T, device=idx.device, dtype=torch.bool), diagonal=1
        )
        attn_mask = torch.zeros(T, T, device=idx.device)
        attn_mask = attn_mask.masked_fill(causal, float("-inf"))
        for blk in self.blocks:
            x = blk(x, attn_mask)
        x = self.norm(x)
        return self.head(x)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class BaselineLM(_LMBase):
    block_cls = _BaselineBlock


class SQTLM(_LMBase):
    block_cls = _SQTBlock


class HybridLM(nn.Module):
    """Layer-wise hybrid: first ``n_sqt_layers`` use SQT block, the
    remaining ``n_layers - n_sqt_layers`` use baseline block.

    Used to test the "early layers don't need content-based Q"
    hypothesis: if the first 1-2 layers can be SQT with little
    perplexity damage, but replacing all of them ruins the model,
    that is a clean signal about layer-wise role of attention.
    """

    def __init__(self, cfg: LMConfig, n_sqt_layers: int):
        super().__init__()
        if not 0 <= n_sqt_layers <= cfg.n_layers:
            raise ValueError(
                f"n_sqt_layers must be in [0, {cfg.n_layers}], got {n_sqt_layers}"
            )
        self.cfg = cfg
        self.n_sqt_layers = n_sqt_layers
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        blocks: list[nn.Module] = []
        for i in range(cfg.n_layers):
            if i < n_sqt_layers:
                blocks.append(_SQTBlock(cfg))
            else:
                blocks.append(_BaselineBlock(cfg))
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

    def forward(self, idx: Tensor) -> Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        causal = torch.triu(
            torch.ones(T, T, device=idx.device, dtype=torch.bool), diagonal=1
        )
        attn_mask = torch.zeros(T, T, device=idx.device)
        attn_mask = attn_mask.masked_fill(causal, float("-inf"))
        for blk in self.blocks:
            x = blk(x, attn_mask)
        x = self.norm(x)
        return self.head(x)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
