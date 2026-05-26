# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] — 2026-05-26

### Added
- `BaselineLM`, `SQTLM`, `HybridLM` in `src/sqt/model.py`.
- Size sweep benchmark `bench/sweep.py` (tiny / small / medium).
- Layer-wise hybrid sweep benchmark `bench/layer_sweep.py`.
- Smoke tests in `tests/test_smoke.py`.
- `docs/design.md`, `docs/results.md`.
- Apache-2.0 license, `CITATION.cff`.

### Measured
- tiny (305 k): SQT +3.4 % ppl vs baseline.
- small (2.2 M): SQT +35.5 % ppl vs baseline.
- medium (7 M): SQT +22.9 % ppl vs baseline.

### Known limits
- Single-seed runs only.
- Character-level Tiny Shakespeare only.
- 2000 training steps only.
