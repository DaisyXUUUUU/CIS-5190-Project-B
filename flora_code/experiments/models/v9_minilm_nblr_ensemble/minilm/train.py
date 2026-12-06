"""Fine-tune v8 (MiniLM-L6, pure PyTorch) on headline text.

From this folder (needs init_state.pt = pretrained MiniLM converted by build.py):
  python train.py --check A     # temporal holdout A (val 2025+), prints val acc after each epoch
  python train.py --check B     # temporal holdout B (val 2024 H2)
  python train.py               # train on all of ../../data/train_full.csv, write model.pt
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import Model
from preprocess import headline_text, label_of


def load(csv_path):
    seen, out = set(), []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            h, lab = headline_text(r["url"]), label_of(r["url"])
            if not lab or len(h.split()) < 3 or (h, lab) in seen:
                continue
            seen.add((h, lab))
            out.append((h, int(lab == "NBC"), r.get("origin", ""), (r.get("lastmod") or "")[:7]))
    return out


def split(data, lo, hi, seed=0):
    tr = [d for d in data if d[2] == "provided" or (d[2] == "scraped" and d[3] and d[3] < lo)]
    late = [d for d in data if d[2] == "scraped" and lo <= d[3] < hi]
    rng = random.Random(seed)
    f, n = [d for d in late if d[1] == 0], [d for d in late if d[1] == 1]
    k = min(len(f), len(n))
    return tr, rng.sample(f, k) + rng.sample(n, k)


@torch.no_grad()
def accuracy(m, data, bs=256):
    m.eval()
    p = []
    for i in range(0, len(data), bs):
        p += m.predict([d[0] for d in data[i:i + bs]])
    return float(np.mean([a == d[1] for a, d in zip(p, data)]))


def train(m, data, epochs, lr, head_lr, bs=32, val=None, seed=0):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    head = [p for n, p in m.named_parameters() if n.startswith("classifier")]
    body = [p for n, p in m.named_parameters() if not n.startswith("classifier")]
    opt = torch.optim.AdamW([{"params": body, "lr": lr}, {"params": head, "lr": head_lr}], weight_decay=0.01)
    steps = epochs * math.ceil(len(data) / bs)
    warm = int(0.06 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / (steps - warm)))
    y = np.array([d[1] for d in data])
    cw = torch.tensor([len(y) / (2 * (y == 0).sum()), len(y) / (2 * (y == 1).sum())], dtype=torch.float32)
    for ep in range(epochs):
        m.train()
        idx = list(range(len(data)))
        rng.shuffle(idx)
        t, tot = time.time(), 0.0
        for i in range(0, len(idx), bs):
            b = [data[j] for j in idx[i:i + bs]]
            loss = F.cross_entropy(m.logits([d[0] for d in b]), torch.tensor([d[1] for d in b]), weight=cw)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        msg = f"epoch {ep + 1}: loss {tot / len(data):.4f} ({time.time() - t:.0f}s)"
        if val is not None:
            msg += f" | val acc {accuracy(m, val):.4f}"
        print(msg, flush=True)
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="../../../data/train_full.csv")
    ap.add_argument("--init", default="init_state.pt")
    ap.add_argument("--check", choices=["A", "B"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--out", default="model.pt")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    data = load(args.csv)
    m = Model()
    m.load_state_dict(torch.load(args.init, map_location="cpu"))
    if args.check:
        lo, hi = ("2025-01", "9999") if args.check == "A" else ("2024-07", "2025-01")
        tr, va = split(data, lo, hi)
        print(f"train {len(tr)} | val {args.check} {len(va)}")
        train(m, tr, args.epochs, args.lr, args.head_lr, val=va)
        return
    train(m, data, args.epochs, args.lr, args.head_lr)
    torch.save(m.state_dict(), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
