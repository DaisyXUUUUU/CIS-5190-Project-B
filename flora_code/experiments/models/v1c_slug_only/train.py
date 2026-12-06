"""Train the hashed n-gram logistic-regression model.

python train.py --csv url_train.csv            # 80/20 split, report val accuracy, save model.pt
python train.py --csv url_train.csv --full     # train on all rows for the leaderboard
"""
from __future__ import annotations

import argparse
import csv
import random

import torch
import torch.nn.functional as F

from model import LABELS, Model, featurize
from preprocess import normalize_link


def load(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = [r[0] for r in csv.reader(f)][1:]
    data = []
    for raw in rows:
        path, label = normalize_link(raw)
        if label is None:  # cleaning happens here, never inside prepare_data
            continue
        data.append((raw, path, label))
    # drop exact duplicate paths (keeps the split honest)
    seen, out = set(), []
    for d in data:
        if d[1] not in seen:
            seen.add(d[1])
            out.append(d)
    return out


def stratified_split(data, val_frac, seed):
    rng = random.Random(seed)
    tr, va = [], []
    for lab in LABELS:
        part = [d for d in data if d[2] == lab]
        rng.shuffle(part)
        k = int(len(part) * val_frac)
        va += part[:k]
        tr += part[k:]
    rng.shuffle(tr)
    return tr, va


def fit(train, epochs=60, lr=0.5, wd=1e-6, seed=0):
    torch.manual_seed(seed)
    model = Model()
    X = featurize([d[1] for d in train])
    y = torch.tensor([LABELS.index(d[2]) for d in train])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(model(X), y) + wd * model.linear.weight.pow(2).sum()
        loss.backward()
        opt.step()
    model.eval()
    return model


def accuracy(model, data):
    if not data:
        return float("nan")
    preds = model.predict([d[1] for d in data])
    preds = [LABELS[p] if isinstance(p, int) else p for p in preds]  # ints -> label names
    return sum(p == d[2] for p, d in zip(preds, data)) / len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="../../url_train.csv")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--out", default="model.pt")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = load(args.csv)
    print(f"rows after cleaning: {len(data)}")
    if args.full:
        model = fit(data, seed=args.seed)
    else:
        tr, va = stratified_split(data, 0.2, args.seed)
        model = fit(tr, seed=args.seed)
        print(f"train acc {accuracy(model, tr):.4f} | val acc {accuracy(model, va):.4f}  (n_val={len(va)})")
        # robustness check: NBC links outside the 'select/shopping' section
        hard = [d for d in va if not d[1].startswith("/select/")]
        nbc_hard = [d for d in hard if d[2] == "NBC"]
        print(f"val acc excl. /select/: {accuracy(model, hard):.4f}  (n={len(hard)}, NBC={len(nbc_hard)})")
        with open("url_val.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["url"])
            w.writerows([[d[0]] for d in va])
    torch.save(model.state_dict(), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
