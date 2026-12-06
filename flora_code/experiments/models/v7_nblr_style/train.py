"""Train v7 (NB-LR + style features) and export model.pt.

From this folder:
  python train.py --check   # temporal holdout; should print about 0.837
  python train.py           # train on all of ../../data/train_full.csv, write model.pt
"""
from __future__ import annotations

import argparse
import csv
import random

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

import scipy.sparse as sp

from model import N_WORD, N_CHAR, Model, binary_features, style_features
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


def accuracy(m, data):
    p = m.predict([d[0] for d in data])
    return float(np.mean([a == d[1] for a, d in zip(p, data)]))


def temporal_split(data, seed=0):
    train = [d for d in data if d[2] == "provided" or (d[2] == "scraped" and d[3] and d[3] < "2025-01")]
    late = [d for d in data if d[2] == "scraped" and d[3] >= "2025-01"]
    rng = random.Random(seed)
    fox, nbc = [d for d in late if d[1] == 0], [d for d in late if d[1] == 1]
    k = min(len(fox), len(nbc))
    return train, rng.sample(fox, k) + rng.sample(nbc, k)




def fit(data, C):
    texts = [d[0] for d in data]
    X = binary_features(texts)
    y = np.array([d[1] for d in data])
    p = np.asarray(X[y == 1].sum(0)).ravel() + 1.0
    q = np.asarray(X[y == 0].sum(0)).ravel() + 1.0
    r = np.log((p / p.sum()) / (q / q.sum()))
    S = style_features(texts)
    mu, sd = S.mean(0), S.std(0) + 1e-6
    Z = sp.hstack([X.multiply(r).tocsr(), sp.csr_matrix((S - mu) / sd)]).tocsr()
    lr = LogisticRegression(C=C, max_iter=4000, class_weight="balanced").fit(Z, y)
    n = N_WORD + N_CHAR
    m = Model()
    with torch.no_grad():
        m.weight.copy_(torch.tensor(r * lr.coef_[0][:n], dtype=torch.float32))
        m.style_weight.copy_(torch.tensor(lr.coef_[0][n:], dtype=torch.float32))
        m.bias.copy_(torch.tensor(lr.intercept_, dtype=torch.float32))
        m.style_mean.copy_(torch.tensor(mu, dtype=torch.float32))
        m.style_std.copy_(torch.tensor(sd, dtype=torch.float32))
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="../../data/train_full.csv")
    ap.add_argument("--C", type=float, default=0.05)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default="model.pt")
    args = ap.parse_args()
    data = load(args.csv)
    if args.check:
        tr, va = temporal_split(data)
        print(f"train {len(tr)} | temporal val {len(va)} | acc {accuracy(fit(tr, args.C), va):.4f}")
        return
    m = fit(data, args.C)
    print(f"trained on {len(data)} headlines | train acc {accuracy(m, data):.4f}")
    torch.save(m.state_dict(), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
