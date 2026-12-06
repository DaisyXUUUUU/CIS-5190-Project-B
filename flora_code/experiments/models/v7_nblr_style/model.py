"""Project B model v7: NB-LR + 5 headline style features. Base:
NB-LR (naive-Bayes-weighted logistic regression) on hashed word 1-2 grams +
char_wb 2-5 grams of the headline.

Each feature is binary (present / absent). Training scales it by its naive-Bayes log-count ratio r_j,
then fits logistic regression with weights w_j. At inference both collapse into one weight per feature,
weight_j = r_j * w_j, so the learned state is one fixed-size vector plus a bias.

v7 adds 5 standardized style features with their own LR weights: word count, share of
function words, mean word length, contains "s" (possessive left after apostrophes are dropped),
contains "live"/"updates".

Input: headline text from preprocess.py. Output: 0 = FoxNews, 1 = NBC.
"""
from __future__ import annotations

from typing import Any, Iterable, List

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import HashingVectorizer
from torch import nn

N_WORD = 2 ** 20
N_CHAR = 2 ** 20
N_FEATURES = N_WORD + N_CHAR
N_STYLE = 5
STOP = set("a an the of in on at to for from by with as is are was were be been it its this that and or but "
           "not after before over into about s t".split())


def style_features(texts: List[str]) -> np.ndarray:
    out = np.zeros((len(texts), N_STYLE))
    for i, t in enumerate(texts):
        w = t.split()
        n = len(w)
        out[i] = [n / 10, sum(x in STOP for x in w) / max(n, 1), (np.mean([len(x) for x in w]) / 6) if w else 0.0,
                  float("s" in w), float(any(x in ("live", "updates") for x in w))]
    return out


def binary_features(texts: List[str]) -> sp.csr_matrix:
    word = HashingVectorizer(n_features=N_WORD, ngram_range=(1, 2), alternate_sign=False, norm=None, binary=True)
    char = HashingVectorizer(n_features=N_CHAR, analyzer="char_wb", ngram_range=(2, 5), alternate_sign=False, norm=None, binary=True)
    return sp.hstack([word.transform(texts), char.transform(texts)]).tocsr().astype(np.float64)


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(N_FEATURES))
        self.bias = nn.Parameter(torch.zeros(1))
        self.register_buffer("style_mean", torch.zeros(N_STYLE))
        self.register_buffer("style_std", torch.ones(N_STYLE))
        self.style_weight = nn.Parameter(torch.zeros(N_STYLE))

    def decision(self, texts: List[str]) -> np.ndarray:
        S = (style_features(texts) - self.style_mean.double().numpy()) / self.style_std.double().numpy()
        return (binary_features(texts) @ self.weight.detach().double().numpy()
                + S @ self.style_weight.detach().double().numpy() + float(self.bias))

    @torch.no_grad()
    def predict(self, batch: Iterable[Any]) -> List[int]:
        texts = [str(x) if x is not None else "" for x in batch]
        if not texts:
            return []
        return (self.decision(texts) > 0).astype(int).tolist()


def get_model() -> Model:
    return Model()
