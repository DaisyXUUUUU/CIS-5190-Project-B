"""Shared by the training scripts (not needed by the leaderboard): load train_full_v3.csv,
compute sample weights and the fixed holdout.

Holdout = 20% of the provided url_train.csv rows, chosen by a hash of the URL, so every script
(and every rerun) uses exactly the same rows. It is the closest thing to the leaderboard test
set we have, so all model selection and the stacking weights use it, and nothing trains on it.

Sample weight = 0.3 for links dated 2021-2022 (they lowered CV accuracy when given full weight,
see data/build_dataset.ipynb), 1.0 otherwise.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd

from preprocess import headline_text, label_of

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "..", "data", "train_full_v3.csv")
OLD_WEIGHT = 0.3


def is_holdout(url: str) -> bool:
    return int(hashlib.md5(url.encode("utf-8")).hexdigest()[:8], 16) % 5 == 0


def load(path: str = DEFAULT_DATA) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["text"] = d.url.map(headline_text)
    d["y"] = d.url.map(label_of)
    year = pd.to_datetime(d.lastmod, errors="coerce", utc=True, format="mixed").dt.year
    d["weight"] = np.where(year < 2023, OLD_WEIGHT, 1.0)
    d["holdout"] = (d.origin == "provided") & d.url.map(is_holdout)
    d = d[(d.y >= 0) & (d.text != "")].reset_index(drop=True)
    return d
