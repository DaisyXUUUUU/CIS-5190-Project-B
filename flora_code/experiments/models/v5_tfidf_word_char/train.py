"""Train v5 (hashed word + char TF-IDF -> logistic regression) and export model.pt.

From this folder:
  python train.py --check   # temporal holdout (train < 2025, val 2025+ balanced); should print about 0.82
  python train.py           # train on all data in ../../data/train_full.csv, write model.pt
"""
from __future__ import annotations

import argparse
import csv
import random

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression

from model import Model, raw_counts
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


def fit(data, C):
    texts = [d[0] for d in data]
    y = np.array([d[1] for d in data])
    counts = raw_counts(texts)
    tf = TfidfTransformer(sublinear_tf=True).fit(counts)
    lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(tf.transform(counts), y)
    m = Model()
    m.idf.copy_(torch.tensor(tf.idf_, dtype=torch.float32))
    with torch.no_grad():
        m.weight.copy_(torch.tensor(lr.coef_[0], dtype=torch.float32))
        m.bias.copy_(torch.tensor(lr.intercept_, dtype=torch.float32))
    m.eval()
    return m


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="../../data/train_full.csv")
    ap.add_argument("--C", type=float, default=10.0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default="model.pt")
    args = ap.parse_args()
    data = load(args.csv)
    if args.check:
        tr, va = temporal_split(data)
        m = fit(tr, args.C)
        print(f"train {len(tr)} | temporal val {len(va)} | acc {accuracy(m, va):.4f}")
        return
    m = fit(data, args.C)
    print(f"trained on {len(data)} headlines | train acc {accuracy(m, data):.4f}")
    torch.save(m.state_dict(), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
