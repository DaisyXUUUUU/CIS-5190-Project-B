"""Project B model v5: TF-IDF over hashed word 1-2 grams + char_wb 2-5 grams -> logistic regression.

Input: headline text from preprocess.py. Output: 0 = FoxNews, 1 = NBC.

sklearn's HashingVectorizer is stateless (no vocabulary), so the only learned state is
two fixed-size vectors (IDF weights, LR weights) plus a bias, stored as tensors. Their
shapes never change, so the leaderboard's state_dict loading always matches.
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


def make_vectorizers():
    word = HashingVectorizer(n_features=N_WORD, ngram_range=(1, 2), alternate_sign=False, norm=None)
    char = HashingVectorizer(n_features=N_CHAR, analyzer="char_wb", ngram_range=(2, 5), alternate_sign=False, norm=None)
    return word, char


def raw_counts(texts: List[str]) -> sp.csr_matrix:
    word, char = make_vectorizers()
    return sp.hstack([word.transform(texts), char.transform(texts)]).tocsr()


def tfidf(counts: sp.csr_matrix, idf: np.ndarray) -> sp.csr_matrix:
    """Same as sklearn TfidfTransformer(sublinear_tf=True, norm='l2') with a fitted idf."""
    X = counts.astype(np.float64).tocsr(copy=True)
    X.data = 1.0 + np.log(X.data)
    X = X.multiply(idf.reshape(1, -1)).tocsr()
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return sp.diags(1.0 / norms) @ X


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("idf", torch.ones(N_FEATURES))
        self.weight = nn.Parameter(torch.zeros(N_FEATURES))
        self.bias = nn.Parameter(torch.zeros(1))

    def decision(self, texts: List[str]) -> np.ndarray:
        X = tfidf(raw_counts(texts), self.idf.detach().double().numpy())
        return X @ self.weight.detach().double().numpy() + float(self.bias)

    @torch.no_grad()
    def predict(self, batch: Iterable[Any]) -> List[int]:
        texts = [str(x) if x is not None else "" for x in batch]
        if not texts:
            return []
        return (self.decision(texts) > 0).astype(int).tolist()


def get_model() -> Model:
    return Model()
