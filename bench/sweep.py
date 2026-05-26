"""SQT vs baseline — perplexity sweep across model sizes.

For each (d_model, d_ff, n_layers) configuration, train both
``BaselineLM`` and ``SQTLM`` on Tiny Shakespeare for the same number
of steps, then compare evaluation perplexity, parameter count, and
forward-time. We also measure two efficiency numbers:

  * ``inference_ms_per_seq`` — time for one forward at eval batch size
    averaged over a few warmups.

The hypothesis is that SQT matches the baseline within a small
perplexity margin while saving ``q_proj`` parameters and time.

Three configurations are swept by default:

  * ``tiny``  — d_model 128, 2 layers, ~300k params (matches our
                 earlier ablate_q probe)
  * ``small`` — d_model 256, 4 layers, ~3M params
  * ``medium``— d_model 384, 6 layers, ~10M params
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from sqt.model import BaselineLM, LMConfig, SQTLM


SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/"
    "tinyshakespeare/input.txt"
)


def load_corpus(cache: Path) -> str:
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        print(f"[sweep] downloading tiny shakespeare to {cache}")
        urllib.request.urlretrieve(SHAKESPEARE_URL, cache)
    return cache.read_text(encoding="utf-8")


class CharDataset(Dataset):
    def __init__(self, data: torch.Tensor, seq_len: int, n_examples: int, seed: int):
        self.data = data
        self.seq_len = seq_len
        self.n = n_examples
        gen = torch.Generator().manual_seed(seed)
        max_start = data.shape[0] - seq_len - 1
        self.starts = torch.randint(0, max_start, (n_examples,), generator=gen).tolist()

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):  # type: ignore[no-untyped-def]
        s = self.starts[i]
        x = self.data[s : s + self.seq_len]
        y = self.data[s + 1 : s + 1 + self.seq_len]
        return x, y


def _infinite(loader):
    while True:
        for batch in loader:
            yield batch


def train(
    model, train_loader: DataLoader, eval_loader: DataLoader,
    *, n_steps: int, lr: float, device: str, label: str, log_every: int = 200,
) -> dict:
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    iter_loader = _infinite(train_loader)
    t0 = time.perf_counter()
    last_loss = float("nan")
    for step in range(1, n_steps + 1):
        x, y = next(iter_loader)
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
        if step % log_every == 0 or step == n_steps:
            print(f"  [{label}] step {step:5d}  loss {last_loss:.3f}")
    elapsed_train = time.perf_counter() - t0

    eval_loss = evaluate(model, eval_loader, device=device)
    inf_ms = bench_inference(model, eval_loader, device=device)
    return {
        "label": label,
        "n_params": model.n_params(),
        "train_seconds": round(elapsed_train, 1),
        "final_train_loss": last_loss,
        "eval_loss": eval_loss,
        "eval_ppl": float(torch.tensor(eval_loss).exp().item()),
        "inference_ms_per_seq": round(inf_ms, 3),
    }


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: str) -> float:
    model.eval()
    total = 0.0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
        )
        total += float(loss.item()) * x.shape[0]
        n += x.shape[0]
    model.train()
    return total / max(n, 1)


@torch.no_grad()
def bench_inference(model, loader: DataLoader, device: str, n_warmup: int = 3, n_iter: int = 20) -> float:
    """Return per-sequence forward time in milliseconds."""
    model.eval()
    batch = next(iter(loader))[0].to(device)
    # Warmup
    for _ in range(n_warmup):
        _ = model(batch)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        _ = model(batch)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    per_seq = elapsed / (n_iter * batch.shape[0])
    model.train()
    return per_seq * 1000.0


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


@dataclass
class SizeSpec:
    name: str
    d_model: int
    n_heads: int
    n_layers: int
    d_ff: int


SIZES = {
    "tiny":   SizeSpec("tiny",   d_model=128, n_heads=4, n_layers=2, d_ff=256),
    "small":  SizeSpec("small",  d_model=256, n_heads=4, n_layers=4, d_ff=512),
    "medium": SizeSpec("medium", d_model=384, n_heads=6, n_layers=6, d_ff=768),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sizes", nargs="+", default=["tiny", "small", "medium"],
        choices=list(SIZES.keys()),
    )
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--corpus", default="bench/data/shakespeare.txt")
    parser.add_argument("--out", default="bench/results/sweep.json")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[sweep] device={device}, sizes={args.sizes}, steps={args.steps}")

    text = load_corpus(Path(args.corpus))
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    split = int(data.shape[0] * 0.9)
    train_data, eval_data = data[:split], data[split:]
    print(f"[sweep] corpus chars={data.shape[0]}, vocab={len(chars)}")

    train_ds = CharDataset(train_data, seq_len=args.seq_len, n_examples=4096, seed=0)
    eval_ds = CharDataset(eval_data, seq_len=args.seq_len, n_examples=512, seed=1)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    eval_loader = DataLoader(eval_ds, batch_size=args.batch, shuffle=False)

    results: list[dict] = []
    for size_name in args.sizes:
        spec = SIZES[size_name]
        cfg = LMConfig(
            vocab_size=len(chars),
            d_model=spec.d_model, n_heads=spec.n_heads,
            n_layers=spec.n_layers, d_ff=spec.d_ff,
            max_seq_len=args.seq_len,
        )
        for variant in ("baseline", "sqt"):
            print()
            print("=" * 60)
            print(f"  TRAIN — size={size_name} variant={variant}")
            print("=" * 60)
            torch.manual_seed(0)
            if variant == "baseline":
                model = BaselineLM(cfg)
            else:
                model = SQTLM(cfg)
            print(f"  params: {model.n_params():,}")
            stat = train(
                model, train_loader, eval_loader,
                n_steps=args.steps, lr=args.lr, device=device,
                label=f"{size_name}/{variant}",
            )
            stat["size"] = size_name
            stat["variant"] = variant
            results.append(stat)
            print(
                f"  -> ppl={stat['eval_ppl']:.2f}  "
                f"params={stat['n_params']:,}  "
                f"inf_ms={stat['inference_ms_per_seq']:.2f}"
            )
            del model
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

    # ----- Summary --------------------------------------------------
    print()
    print("=" * 70)
    print("  SQT vs baseline — summary")
    print("=" * 70)
    header = (
        f"{'size':>7} {'variant':>9} {'params':>11} "
        f"{'ppl':>7} {'inf_ms':>8} {'delta_ppl':>10} {'delta_inf':>10}"
    )
    print(header)
    summary_lines: list[str] = []
    by_size: dict[str, dict] = {}
    for r in results:
        by_size.setdefault(r["size"], {})[r["variant"]] = r
    for size_name in args.sizes:
        b = by_size[size_name]["baseline"]
        s = by_size[size_name]["sqt"]
        delta_ppl = (s["eval_ppl"] - b["eval_ppl"]) / max(b["eval_ppl"], 1e-9) * 100
        delta_inf = (s["inference_ms_per_seq"] - b["inference_ms_per_seq"]) / max(b["inference_ms_per_seq"], 1e-9) * 100
        line_b = (
            f"{size_name:>7} {'baseline':>9} {b['n_params']:>11,} "
            f"{b['eval_ppl']:>7.2f} {b['inference_ms_per_seq']:>8.2f} "
            f"{0.0:>+9.1f}% {0.0:>+9.1f}%"
        )
        line_s = (
            f"{size_name:>7} {'sqt':>9} {s['n_params']:>11,} "
            f"{s['eval_ppl']:>7.2f} {s['inference_ms_per_seq']:>8.2f} "
            f"{delta_ppl:>+9.1f}% {delta_inf:>+9.1f}%"
        )
        print(line_b)
        print(line_s)
        summary_lines.append(line_b)
        summary_lines.append(line_s)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": vars(args),
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"[sweep] wrote {args.out}")


if __name__ == "__main__":
    main()
