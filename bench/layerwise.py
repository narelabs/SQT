"""Layer-wise hybrid sweep: where in the stack does Q matter?

We train ``HybridLM`` with ``n_sqt_layers`` ranging from 0 (full
baseline) to ``n_layers`` (full SQT) and report perplexity at each
point.  If perplexity stays close to baseline for small
``n_sqt_layers`` and degrades sharply as it approaches ``n_layers``,
that is direct evidence that early layers tolerate static Q while
deeper layers need content-based Q.

We use the ``small`` size from ``bench.sweep`` because at that size
the gap between baseline and SQT is largest (8.47 vs 11.49 in our
earlier run) — there is room for partial replacements to interpolate.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from bench.sweep import (
    CharDataset,
    SIZES,
    bench_inference,
    evaluate,
    load_corpus,
    train,
)
from sqt.model import BaselineLM, HybridLM, LMConfig, SQTLM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default="small", choices=list(SIZES.keys()))
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--corpus", default="bench/data/shakespeare.txt")
    parser.add_argument("--out", default="bench/results/layerwise.json")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    spec = SIZES[args.size]
    print(f"[layerwise] device={device}, size={args.size}, n_layers={spec.n_layers}")

    text = load_corpus(Path(args.corpus))
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    split = int(data.shape[0] * 0.9)
    train_data, eval_data = data[:split], data[split:]

    train_ds = CharDataset(train_data, seq_len=args.seq_len, n_examples=4096, seed=0)
    eval_ds = CharDataset(eval_data, seq_len=args.seq_len, n_examples=512, seed=1)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    eval_loader = DataLoader(eval_ds, batch_size=args.batch, shuffle=False)

    cfg = LMConfig(
        vocab_size=len(chars),
        d_model=spec.d_model, n_heads=spec.n_heads,
        n_layers=spec.n_layers, d_ff=spec.d_ff,
        max_seq_len=args.seq_len,
    )

    results: list[dict] = []
    for n_sqt in range(0, cfg.n_layers + 1):
        print()
        print("=" * 60)
        print(f"  n_sqt_layers = {n_sqt} / {cfg.n_layers}")
        print("=" * 60)
        torch.manual_seed(0)
        model = HybridLM(cfg, n_sqt_layers=n_sqt)
        print(f"  params: {model.n_params():,}")
        stat = train(
            model, train_loader, eval_loader,
            n_steps=args.steps, lr=args.lr, device=device,
            label=f"hyb-{n_sqt}of{cfg.n_layers}",
        )
        stat["n_sqt_layers"] = n_sqt
        stat["n_total_layers"] = cfg.n_layers
        results.append(stat)
        print(
            f"  -> ppl={stat['eval_ppl']:.2f}  "
            f"params={stat['n_params']:,}  "
            f"inf_ms={stat['inference_ms_per_seq']:.2f}"
        )
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    print()
    print("=" * 70)
    print(f"  layer-wise summary (size={args.size}, n_layers={cfg.n_layers})")
    print("=" * 70)
    base_ppl = results[0]["eval_ppl"]
    print(f"{'n_sqt':>6} {'params':>11} {'ppl':>7} {'inf_ms':>8} {'delta_ppl%':>11}")
    for r in results:
        delta = (r["eval_ppl"] - base_ppl) / max(base_ppl, 1e-9) * 100
        print(
            f"{r['n_sqt_layers']:>6d} {r['n_params']:>11,} "
            f"{r['eval_ppl']:>7.2f} {r['inference_ms_per_seq']:>8.2f} "
            f"{delta:>+10.1f}%"
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "results": results}, f, indent=2)
    print(f"[layerwise] wrote {args.out}")


if __name__ == "__main__":
    main()
