"""Step 2: train the NB-LR part (CPU, a few minutes).

    python 2_train_nblr.py        # data/train_v15_weighted.csv -> parts/nblr.pt

NB-LR (naive-Bayes-weighted logistic regression, Wang & Manning 2012) + 5 style features:
- features: binary hashed word 1-2 grams + char_wb 2-5 grams (2^20 each), each scaled by its naive-Bayes log-count
  ratio r = log(p_NBC / p_Fox), computed with the sample weights;
- style: word count, function-word share, mean word length, a lone "s" (from "trump's"), "live"/"updates" (standardized);
- logistic regression C=0.05, class-balanced, sample-weighted. r and the LR weights are folded into one vector.
The feature code is imported from submission/model.py, so training and prediction use exactly the same features.
"""
import csv
import os
import sys

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "submission"))
from model import N_FEATURES, binary_features, style_features  # noqa: E402

rows = [(r["headline"], int(r["label"]), float(r["weight"]))
        for r in csv.DictReader(open(os.path.join(HERE, "data", "train_v15_weighted.csv"), encoding="utf-8"))]
X = [d[0] for d in rows]
y = np.array([d[1] for d in rows])
w = np.array([d[2] for d in rows])
w = w / w.mean()

A = binary_features(X)
p = np.asarray(A[y == 1].T @ w[y == 1]).ravel() + 1
q = np.asarray(A[y == 0].T @ w[y == 0]).ravel() + 1
r = np.log((p / p.sum()) / (q / q.sum()))
S = style_features(X)
mu, sd = S.mean(0), S.std(0) + 1e-6
Z = sp.hstack([A.multiply(r).tocsr(), sp.csr_matrix((S - mu) / sd)]).tocsr()
lr = LogisticRegression(C=0.05, max_iter=4000, class_weight="balanced").fit(Z, y, sample_weight=w)

part = {
    "weight": torch.tensor(r * lr.coef_[0][:N_FEATURES], dtype=torch.float32),
    "bias": torch.tensor(lr.intercept_, dtype=torch.float32),
    "style_weight": torch.tensor(lr.coef_[0][N_FEATURES:], dtype=torch.float32),
    "style_mean": torch.tensor(mu, dtype=torch.float32),
    "style_std": torch.tensor(sd, dtype=torch.float32),
}
os.makedirs(os.path.join(HERE, "parts"), exist_ok=True)
torch.save(part, os.path.join(HERE, "parts", "nblr.pt"))
print(f"NB-LR trained on {len(rows)} headlines -> parts/nblr.pt (training accuracy {(lr.predict(Z) == y).mean():.4f})")
