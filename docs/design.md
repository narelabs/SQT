# SQT design

## What changes

A standard Transformer attention layer computes

```
Q = x · W_q
K = x · W_k
V = x · W_v
out = softmax(Q Kᵀ / √d) · V
```

SQT keeps `K`, `V`, and the softmax dot-product, and replaces the Q
computation with a fixed lookup:

```
Q = Q_table[positions]   # shape (T, n_heads, head_dim)
```

`Q_table` is a learnable parameter of shape
`(max_seq_len, n_heads, head_dim)`. Every position has its own
"role", and the role does not depend on the token at that position.

## Why try this

Two prior observations motivate the experiment.

1. *PRA probe* (in [`pra/`](https://github.com/narelabs/pra)). A
   small character-level Transformer's queries cluster tightly around
   their global mean: a constant query achieves ~86% of the top-8 key
   recall that the actual content-based query achieves on the same
   data. The Q projection is doing surprisingly little work at this
   scale.

2. *AblateQ probe* (`pra/bench/ablate_q.py`). Replacing Q with a
   single learnable scalar (a *single* constant for all positions)
   raises perplexity by about 2.4 % on the same model. Replacing both
   Q and K with constants raises perplexity by about 4 %.

If a single constant Q costs only 2 %, the natural next question is
whether per-position Q (i.e. SQT) preserves more of the architecture
while still costing little, and whether that holds as the model
scales.

## What `_SQTBlock` does

```python
class _SQTBlock(_BlockBase):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.q_table = nn.Parameter(
            torch.randn(cfg.max_seq_len, cfg.n_heads, self.head_dim) * 0.02
        )

    def _compute_q(self, h):
        B, T, _ = h.shape
        q = self.q_table[:T].permute(1, 0, 2).unsqueeze(0)
        return q.expand(B, -1, -1, -1)
```

Compared with the baseline block:

- The `q_proj` Linear (`d_model²` parameters) is gone.
- A `q_table` Parameter (`max_seq_len * d_model`) is added.
- For sequences shorter than `max_seq_len`, only a slice is used.

When `max_seq_len < d_model`, SQT actually has *fewer* parameters
than the baseline. When `max_seq_len > d_model`, SQT has *more*. In
the configurations in our sweep, the parameter counts are within a
few percent of each other, which we control for in the comparison.

## What `HybridLM` does

`HybridLM(cfg, n_sqt_layers=N)` builds a model where the first `N`
layers use `_SQTBlock` and the remaining `n_layers - N` use
`_BaselineBlock`. Endpoints `N = 0` and `N = n_layers` recover the
plain `BaselineLM` and `SQTLM`. The driver in `bench/layer_sweep.py`
sweeps `N` from 0 to `n_layers` so the perplexity-vs-N curve can be
inspected.

The hypothesis under test there is whether early layers can absorb
SQT cheaper than late layers, motivated by the interpretability
literature suggesting that early layers do mostly local positional
work.

## What is NOT changed

- Token embedding, position embedding, residual connections, layer
  norm placement, MLP block, output head, weight tying — all exactly
  as in the baseline.
- The attention computation `softmax(QKᵀ/√d)V` itself — only the
  *source* of Q changes.
- Causal masking, head splitting, output projection — unchanged.

This is intentional. We want the smallest possible structural delta
between the two architectures so the perplexity gap is attributable
to one decision and not to dozens.

## Open questions

- Does the boundary at ~2 M parameters move with longer training?
- Does it move with BPE tokenisation and a more realistic corpus?
- Is the layer-wise pattern (early-layer-tolerance) actually present
  at higher scales, or is it a small-model artefact?
- What is the right `max_seq_len` budget at inference time when
  the trained `Q_table` was sized for, say, 2048 — does extrapolation
  via interpolation work?
