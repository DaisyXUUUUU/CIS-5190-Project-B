"""Project B model v6: NB-LR (naive-Bayes-weighted logistic regression) on hashed word 1-2 grams +
char_wb 2-5 grams of the headline.

Each feature is binary (present / absent). Training scales it by its naive-Bayes log-count ratio r_j,
then fits logistic regression with weights w_j. At inference both collapse into one weight per feature,
weight_j = r_j * w_j, so the learned state is one fixed-size vector plus a bias.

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


def binary_features(texts: List[str]) -> sp.csr_matrix:
    word = HashingVectorizer(n_features=N_WORD, ngram_range=(1, 2), alternate_sign=False, norm=None, binary=True)
    char = HashingVectorizer(n_features=N_CHAR, analyzer="char_wb", ngram_range=(2, 5), alternate_sign=False, norm=None, binary=True)
    return sp.hstack([word.transform(texts), char.transform(texts)]).tocsr().astype(np.float64)


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(N_FEATURES))
        self.bias = nn.Parameter(torch.zeros(1))

    def decision(self, texts: List[str]) -> np.ndarray:
        return binary_features(texts) @ self.weight.detach().double().numpy() + float(self.bias)

    @torch.no_grad()
    def predict(self, batch: Iterable[Any]) -> List[int]:
        texts = [str(x) if x is not None else "" for x in batch]
        if not texts:
            return []
        return (self.decision(texts) > 0).astype(int).tolist()


def get_model() -> Model:
    return Model()
