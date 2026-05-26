# Contributing

Bug reports, repro reports, and PRs are welcome. The goal of this
repo is to keep the experiment honest and reproducible — not to ship
a polished framework.

## Useful contributions

- **Multi-seed runs**. The current numbers are single-seed. Running
  the sweep with seeds 1 and 2 and posting the JSON files would
  upgrade `docs/results.md`.
- **BPE / word-level**. Tiny Shakespeare is character-level. Running
  a similar sweep on WikiText-103 with a BPE tokenizer would tell us
  whether the size boundary moves.
- **Larger sizes**. RTX 3050 caps us around 7 M parameters with
  this code. If you have an A6000 / H100 / TPU, running the sweep
  at 50 M and 200 M params would extend the boundary picture.
- **Different position-Q parameterisations**. Right now `Q_table` is
  a flat learnable tensor. Sinusoidal-derived, low-rank-factorised,
  or shared-across-heads variants are all natural ablations.

## How to run the tests

```bash
pip install -e .
pytest -q
```

## Code style

Plain PyTorch, no framework. Avoid optional dependencies. Keep
``bench/sweep.py`` runnable on a clean ``torch + numpy`` install.

## Reporting a result

If you ran the sweep on different hardware or with different seeds:

1. Open an issue titled `[results] <hardware> seed <n>`.
2. Paste the final summary table from stdout.
3. Attach the JSON file from `bench/results/`.
4. We will incorporate it into `docs/results.md` and credit you in
   the changelog.
