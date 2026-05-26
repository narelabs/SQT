"""Layer-wise SQT sweep.

For a fixed model size (default = ``small``, 4 layers), train hybrid
variants where the first ``N`` layers use SQT and the remaining
``n_layers - N`` use baseline attention. The endpoints (N=0 and
N=n_layers) reproduce the standard ``BaselineLM`` and ``SQTLM`` from
the previous sweep, so this benchmark can be calibrated against it.

The hypothesis under test: in early layers, content-based queries do
little work — replacing them with a static positional query table
should cost little perplexity. In later layers, content-based
queries do the heavy lifting and replacing them is harmful.

If perplexity grows monotonically with N (number of SQT layers), the
hypothesis is **not** supported: each replaced layer hurts equally.

If perplexity stays flat for the first 1-2 N values and rises sharply
afterwards, the hypothesis **is** supported: only later layers need
content-Q.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from bench.sweep import (
    CharDataset, SIZES, bench_inference, evaluate, load_corpus, train,
    _infinite,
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
    parser.add_argument("--out", default="bench/results/layer_sweep.json")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[layer-sweep] device={device}, size={args.size}")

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

    spec = SIZES[args.size]
    cfg = LMConfig(
        vocab_size=len(chars), d_model=spec.d_model, n_heads=spec.n_heads,
        n_layers=spec.n_layers, d_ff=spec.d_ff, max_seq_len=args.seq_len,
    )
    n_layers = cfg.n_layers
    print(f"[layer-sweep] n_layers={n_layers}; sweeping N in 0..{n_layers}")

    results = []
    for n_sqt in range(n_layers + 1):
        print()
        print("=" * 60)
        print(f"  TRAIN — first {n_sqt}/{n_layers} layers as SQT")
        print("=" * 60)
        torch.manual_seed(0)
        if n_sqt == 0:
            model = BaselineLM(cfg)
        elif n_sqt == n_layers:
            model = SQTLM(cfg)
        else:
            model = HybridLM(cfg, n_sqt_layers=n_sqt)
        print(f"  params: {model.n_params():,}")
        stat = train(
            model, train_loader, eval_loader,
            n_steps=args.steps, lr=args.lr, device=device,
            label=f"N={n_sqt}", log_every=400,
        )
        stat["n_sqt"] = n_sqt
        results.append(stat)
        print(
            f"  -> ppl={stat['eval_ppl']:.2f}  inf_ms={stat['inference_ms_per_seq']:.2f}"
        )
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # ----- Summary --------------------------------------------------
    print()
    print("=" * 70)
    print(f"  Layer-wise SQT sweep (size={args.size}, n_layers={n_layers})")
    print("=" * 70)
    base_ppl = results[0]["eval_ppl"]
    print(f"{'N':>3} {'params':>10} {'ppl':>7} {'inf_ms':>8} {'delta vs N=0':>14}")
    for r in results:
        delta = (r["eval_ppl"] - base_ppl) / max(base_ppl, 1e-9) * 100
        print(
            f"{r['n_sqt']:>3d} {r['n_params']:>10,} "
            f"{r['eval_ppl']:>7.2f} {r['inference_ms_per_seq']:>8.2f} "
            f"{delta:>+12.1f}%"
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {"config": vars(args), "results": results},
            f, indent=2,
        )
    print(f"[layer-sweep] wrote {args.out}")


if __name__ == "__main__":
    main()
