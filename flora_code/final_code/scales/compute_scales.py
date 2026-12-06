"""How the ensemble's scale constants in submission/model.py were derived.

    python scales/compute_scales.py

Each part's raw score (logit NBC - logit Fox, or the NB-LR decision value) has its own spread, so before averaging
each is divided by its standard deviation. The standard deviations were measured on two held-out validation sets
(data/val_2025.csv: 6,000 scraped 2025 headlines; data/val_late.csv: 3,000 from the latest months; both 50/50 and
removed from training), using copies of each part trained WITHOUT those headlines (scores saved in data/*.npy).
  SCALE[part]  = mean over the two sets of std(part score)
  SCALE_SUM    = std of the sum of the four standardized transformer scores
  SCALE_NBLR   = std of the NB-LR score
  score = 0.8 * (sum_k score_k / SCALE[k]) / SCALE_SUM + 0.2 * NB-LR / SCALE_NBLR      (> 0 -> NBC)
The weights 0.8 / 0.2 were chosen on temporal validation sets (v9/v10); refitting them by logistic regression
(stacking) on these sets changes accuracy by < 0.3 pts, so they were kept.
This also prints each part's accuracy and how strongly the parts agree (correlation of scores).
"""
import csv
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PARTS = ["minilm", "electra", "bert", "roberta"]
sets = {}
for vs in ["val_2025", "val_late"]:
    y = np.array([int(r["label"]) for r in csv.DictReader(open(os.path.join(D, f"{vs}.csv"), encoding="utf-8"))])
    sets[vs] = (y, {p: np.load(os.path.join(D, f"{p}_{vs}.npy")).astype(float) for p in PARTS + ["nblr"]})

scale = {p: np.mean([s[p].std() for _, s in sets.values()]) for p in PARTS}
ssum = np.mean([sum(s[p] / scale[p] for p in PARTS).std() for _, s in sets.values()])
snb = np.mean([s["nblr"].std() for _, s in sets.values()])
print("SCALE =", {p: round(v, 2) for p, v in scale.items()}, "| SCALE_SUM =", round(ssum, 2), "| SCALE_NBLR =", round(snb, 2))
print("(submission/model.py uses SCALE = {minilm 4.97, electra 5.39, bert 5.70, roberta 5.76}, SCALE_SUM 3.92, SCALE_NBLR 2.91;\n"
      " its SCALE_SUM was obtained as v14's 2.95 x the 4-vs-3-model ratio on these sets, 3.92 vs 3.91 computed directly: no effect)\n")

for vs, (y, s) in sets.items():
    acc = {p: round(((s[p] > 0) == y).mean(), 4) for p in s}
    T = sum(s[p] / scale[p] for p in PARTS) / ssum
    ens = 0.8 * T + 0.2 * s["nblr"] / snb
    print(f"{vs} (n={len(y)}): accuracy {acc} | ensemble {((ens > 0) == y).mean():.4f}")
    names = PARTS + ["nblr"]
    C = np.corrcoef(np.vstack([s[p] for p in names]))
    print("  score correlations:")
    print("  " + " ".join(f"{n:>8}" for n in [""] + names))
    for i, n in enumerate(names):
        print("  " + f"{n:>8}" + " ".join(f"{C[i, j]:8.2f}" for j in range(len(names))))
