"""Step 1: train the NB-SVM part (CPU, ~1 minute).

  python3 train_linear.py --data ../data/train_full_v3.csv           # -> linear.npz
  python3 train_linear.py --data ../data/train_full_v3.csv --cv      # also 5-fold CV on url_train rows

NB-SVM (Wang & Manning 2012): binary hashed word 1-2 grams + char_wb 2-5 grams, each feature
scaled by its naive-Bayes log-count ratio r = log(p_NBC / p_Fox), then logistic regression.
The scaling and the LR weights are folded into one vector w = r * coef, so model.py only needs
score = X @ w + b. Trained on everything except the holdout (see data_split.py).
"""
from __future__ import annotations

import argparse
import os

import numpy as np
from scipy.sparse import diags
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from data_split import DEFAULT_DATA, HERE, load
from model import nbsvm_features

ALPHA, C = 1.0, 0.3  # chosen by 5-fold CV on url_train rows (C in 0.3/1/3; 0.3 best)


def fit(X, y, w):
    p = ALPHA + X[y == 1].T @ w[y == 1]
    q = ALPHA + X[y == 0].T @ w[y == 0]
    r = np.log((p / p.sum()) / (q / q.sum()))
    lr = LogisticRegression(C=C, max_iter=5000).fit(X @ diags(r), y, sample_weight=w)
    return r * lr.coef_[0], float(lr.intercept_[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--cv", action="store_true")
    args = ap.parse_args()

    d = load(args.data)
    X = nbsvm_features(d.text.tolist())
    y, w = d.y.values, d.weight.values
    tr, ho = ~d.holdout.values, d.holdout.values
    print(f"{len(d)} rows, train {tr.sum()}, holdout {ho.sum()} (provided rows only)")

    if args.cv:  # each fold tests on 1/5 of the provided rows; all scraped rows always train
        prov = np.where(d.origin.values == "provided")[0]
        other = np.where(d.origin.values != "provided")[0]
        accs = []
        for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(prov, y[prov]):
            idx = np.concatenate([prov[a], other])
            wv, bv = fit(X[idx], y[idx], w[idx])
            accs.append(((X[prov[b]] @ wv + bv > 0) == y[prov[b]]).mean())
        print(f"5-fold CV on url_train rows: {np.mean(accs):.4f} +- {np.std(accs):.4f}")

    wv, bv = fit(X[tr], y[tr], w[tr])
    s = X[ho] @ wv + bv
    print(f"holdout accuracy: {((s > 0) == y[ho]).mean():.4f}")
    out = os.path.join(HERE, "linear.npz")
    np.savez_compressed(out, w=wv.astype(np.float32), b=np.float32(bv),
                        holdout_url=d.url[ho].values, holdout_score=s, holdout_y=y[ho])
    print("saved", out)


if __name__ == "__main__":
    main()
