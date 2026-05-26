# SQT — Static-Q Transformer

An empirical study: what happens if you remove the content projection
`Q = W_q(x)` from self-attention and replace it with a learnable
per-position table `Q[t, h]`? Keys and values stay content-based.

If perplexity stays close to a normal Transformer, you save a matmul
per layer, you save the `q_proj` parameter block, and you have a
simpler architecture to reason about. If perplexity collapses, you
learn at what scale content-based queries actually start carrying
weight.

This repo contains the architecture, the benchmark sweep, and the
honest answer.

## TL;DR

We trained both architectures from scratch on Tiny Shakespeare
(character level, 256-token sequences, 2k steps) at three sizes:

| size   | params  | baseline ppl | SQT ppl | Δ ppl  | Δ inference |
| ------ | ------- | ------------ | ------- | ------ | ----------- |
| tiny   | ~300 k  | 11.61        | 12.00   | **+3.4 %**  | -8.3 %      |
| small  | ~2.2 M  | 8.47         | 11.49   | **+35.5 %** | -0.7 %      |
| medium | ~7 M    | 7.80         | 9.59    | **+22.9 %** | -16.2 %     |

Tiny: SQT keeps up. Small and medium: it does not. The transition is
sharp — content-based queries become important somewhere between
~300 k and ~2 M parameters at this training budget.

A separate ablation, `pra/bench/ablate_q.py`, replaces Q with a
single global learnable constant on the same tiny model and measures
+2.4 % ppl. SQT is the natural generalisation of that ablation.

A layer-wise sweep (`bench/layer_sweep.py`) tests whether *some* of
the layers can be SQT without hurting the model — i.e. whether early
layers tolerate static Q better than late ones. See
[`docs/results.md`](docs/results.md) for the up-to-date numbers.

## Why this matters

Standard self-attention spends three projections on every token:
`Q`, `K`, `V`. The Q projection is conceptually special — it is what
makes attention *content-conditional* on the queryer side. SQT asks
how much of that conditionality the model actually uses, and reports
a number rather than an opinion.

The result is a clean architectural boundary: at small enough
scale, you can drop Q. At meaningful scale, you cannot. This is a
useful number to have written down.

## Install

```bash
git clone https://github.com/narelabs/sqt
cd sqt
pip install -e .
```

Requires `torch >= 2.1`. Tiny Shakespeare downloads automatically on
first benchmark run (~1 MB).

## Reproduce

The full size-sweep (3 sizes × 2 variants × 2000 steps) takes about
8-10 minutes on an RTX 3050:

```bash
python -m bench.sweep --sizes tiny small medium --steps 2000
```

Layer-wise sweep on the small model (5 hybrid configurations, ~5
minutes):

```bash
python -m bench.layer_sweep --size small --steps 2000
```

JSON results land in `bench/results/`. A summary is printed to stdout.

## Use the model

```python
import torch
from sqt import LMConfig, BaselineLM, SQTLM, HybridLM

cfg = LMConfig(
    vocab_size=65,
    d_model=256, n_heads=4, n_layers=4,
    d_ff=512, max_seq_len=256,
)

baseline = BaselineLM(cfg)        # standard Transformer
sqt_full = SQTLM(cfg)              # all layers SQT
hybrid = HybridLM(cfg, n_sqt_layers=2)   # first 2 layers SQT, rest baseline

x = torch.randint(0, 65, (1, 64))
print(baseline(x).shape)           # (1, 64, 65)
```

## Repository layout

```
sqt/
├─ src/sqt/
│  ├─ __init__.py
│  └─ model.py            # BaselineLM, SQTLM, HybridLM
├─ bench/
│  ├─ sweep.py            # size sweep
│  ├─ layer_sweep.py      # layer-wise SQT mix
│  └─ results/*.json      # generated outputs
├─ tests/                 # pytest smoke tests
├─ docs/
│  ├─ results.md          # current numbers, plain prose
│  └─ design.md           # architecture and rationale
├─ README.md              # you are here
├─ LICENSE                # Apache-2.0
└─ CITATION.cff
```

## Status

- Architecture and three benchmarks: working.
- Numbers above: reproduced on RTX 3050, seed 0.
- Multi-seed runs and confidence intervals: not done. If you run
  more seeds, please open a PR with the numbers.
- Larger models (50M+) and word-level corpora: not done. The
  evidence above is for character-level Shakespeare only and a
  single training budget.

## Honest limitations

- Tiny Shakespeare is a toy corpus; the boundary at ~2 M params
  may shift on natural-text BPE corpora.
- 2000 training steps is short. At longer training the gap may
  narrow or widen.
- Single seed per configuration. Δ values under ~5 % should be
  treated as noise until reproduced.
- The layer-wise hypothesis ("only late layers need content-Q") is
  intuitive but not yet quantified by us at higher scales.

If you find something different at your scale, file an issue — it
goes straight into `docs/results.md`.

## License

Apache-2.0.
