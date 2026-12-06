"""Per-class check of the final ensemble (V7) on the two held-out 2025 validation sets (Section 4.2 of the report).

    python scales/class_metrics.py

Uses the held-out scores in scales/data/ (each part trained WITHOUT these headlines) and the same combination as
submission/model.py:
    score = 0.8 * (sum_k s_k / SCALE[k]) / SCALE_SUM + 0.2 * s_NBLR / SCALE_NBLR      (> 0 -> NBC)
Prints accuracy, recall and precision for each class, macro-F1, and the confusion matrix.
Both validation sets are balanced (50% Fox, 50% NBC), so macro-F1 is close to accuracy.
"""
import csv
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SCALE = {"minilm": 4.97, "electra": 5.39, "bert": 5.70, "roberta": 5.76}   # as in submission/model.py
SCALE_SUM, SCALE_NBLR = 3.92, 2.91

for vs in ["val_2025", "val_late"]:
    y = np.array([int(r["label"]) for r in csv.DictReader(open(os.path.join(D, f"{vs}.csv"), encoding="utf-8"))])
    s = {p: np.load(os.path.join(D, f"{p}_{vs}.npy")).astype(float) for p in list(SCALE) + ["nblr"]}
    score = 0.8 * sum(s[p] / SCALE[p] for p in SCALE) / SCALE_SUM + 0.2 * s["nblr"] / SCALE_NBLR
    pred = (score > 0).astype(int)                                  # 1 = NBC, 0 = Fox

    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    rec = {"Fox": tn / (tn + fp), "NBC": tp / (tp + fn)}
    pre = {"Fox": tn / (tn + fn), "NBC": tp / (tp + fp)}
    f1 = {c: 2 * pre[c] * rec[c] / (pre[c] + rec[c]) for c in rec}

    print(f"{vs} (n={len(y)}, NBC share {y.mean():.3f})")
    print(f"  accuracy {(pred == y).mean():.4f} | macro-F1 {np.mean(list(f1.values())):.4f}")
    print(f"  recall    Fox {rec['Fox']:.4f}  NBC {rec['NBC']:.4f}")
    print(f"  precision Fox {pre['Fox']:.4f}  NBC {pre['NBC']:.4f}")
    print(f"  confusion (rows = true Fox/NBC, cols = predicted Fox/NBC): [[{tn}, {fp}], [{fn}, {tp}]]")
