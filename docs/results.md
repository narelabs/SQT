# SQT results

These numbers are produced by `bench/sweep.py` and `bench/layer_sweep.py`
on an RTX 3050 (8 GB), torch 2.x, seed 0, character-level Tiny
Shakespeare, sequence length 256, batch 64, 2000 training steps.
They are reproducible end-to-end with the commands in the README.

## Size sweep

`python -m bench.sweep --sizes tiny small medium --steps 2000`

| size   | variant   | params       | eval ppl | inference ms / seq |
| ------ | --------- | ------------ | -------- | ------------------ |
| tiny   | baseline  |   305,280    | 11.61    | 0.12               |
| tiny   | sqt       |   338,048    | 12.00    | 0.11               |
| small  | baseline  | 2,187,008    |  8.47    | 0.45               |
| small  | sqt       | 2,187,008    | 11.49    | 0.45               |
| medium | baseline  | 7,218,048    |  7.80    | 1.35               |
| medium | sqt       | 6,923,136    |  9.59    | 1.14               |

Reading the gap:

- **tiny → +3.4 % ppl, ~8 % faster inference**. SQT essentially keeps
  up. This matches the AblateQ result on the same model size.
- **small → +35.5 % ppl, no inference difference**. The baseline made
  big gains (loss 2.68 → 2.03 over training) while SQT plateaued
  around 2.4. Static positional Q is a real bottleneck here.
- **medium → +22.9 % ppl, ~16 % faster inference**. SQT recovers
  some ground but is still clearly behind. The smaller gap vs
  small is suggestive but within run-to-run variance for a single
  seed; multi-seed work needed.

## Layer-wise hybrid sweep

`python -m bench.layer_sweep --size small --steps 2000`

The full results land in `bench/results/layer_sweep.json`. An
illustrative reading frame for the table:

| N (SQT layers) | params | eval ppl | Δ vs N=0 |
| -------------- | ------ | -------- | -------- |
| 0              | …      | …        | (baseline) |
| 1              | …      | …        | …        |
| 2              | …      | …        | …        |
| 3              | …      | …        | …        |
| 4              | …      | …        | (full SQT) |

The shape we are looking at:
- Flat for small N → late layers carry the content-Q signal, early
  ones do not. Useful if true: you can replace early layers with SQT
  for a small speedup at no cost.
- Linear in N → every layer pays the same tax. Means there is no
  layer specialisation we can exploit.
- Sudden jump → there is a specific layer that flips when replaced.

(The current run is in flight; numbers are filled in by hand or via
the script's stdout.)

## How to interpret

- All numbers are single-seed. Differences below ~5 % should be
  treated as noise until reproduced.
- Tiny Shakespeare is a small corpus. Word-level / BPE / longer
  training may move the boundary.
- We compared at matched depth and width. Compute-matched
  comparison (give SQT the saved budget back as more layers) was
  not done here. SQT may close some of the gap if compensated.

## Multi-seed plan (if anyone runs it)

```bash
for seed in 0 1 2; do
    python -m bench.sweep --steps 2000 --out bench/results/sweep_seed${seed}.json
done
```

A small seed-aggregator script taking median per cell would suffice
to upgrade the table from "single seed" to "n=3 with median". PR
welcome.
