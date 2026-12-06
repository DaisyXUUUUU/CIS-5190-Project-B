from __future__ import annotations

from typing import Iterable, List

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import HashingVectorizer

# Hashed TF-IDF over word 1-2 grams and character 2-5 grams, followed by logistic
# regression. Hashing needs no stored vocabulary, so everything the model learns
# (IDF weights and classifier weights) fits in the state_dict saved as model.pt.
N_FEATURES = 2 ** 20
LABELS = ["FoxNews", "NBC"]


def build_vectorizers() -> List[HashingVectorizer]:
    common = dict(n_features=N_FEATURES, alternate_sign=False, norm=None, lowercase=True)
    return [
        HashingVectorizer(analyzer="word", ngram_range=(1, 2), **common),
        HashingVectorizer(analyzer="char_wb", ngram_range=(2, 5), **common),
    ]


def hashed_counts(texts: List[str]) -> sp.csr_matrix:
    return sp.hstack([v.transform(texts) for v in build_vectorizers()]).tocsr()


def tfidf(counts: sp.csr_matrix, idf: np.ndarray) -> sp.csr_matrix:
    # Same as sklearn TfidfTransformer(sublinear_tf=True, norm="l2")
    x = counts.astype(np.float64).tocsr(copy=True)
    x.data = 1.0 + np.log(x.data)
    x = x.multiply(idf).tocsr()
    norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return sp.diags(1.0 / norms) @ x


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 2 * N_FEATURES
        self.register_buffer("idf", torch.ones(dim))
        self.weight = nn.Parameter(torch.zeros(dim))
        self.bias = nn.Parameter(torch.zeros(1))

    def decision_function(self, texts: List[str]) -> np.ndarray:
        x = tfidf(hashed_counts(texts), self.idf.cpu().double().numpy())
        return x @ self.weight.detach().cpu().double().numpy() + float(self.bias.item())

    @torch.no_grad()
    def predict(self, batch: Iterable[str]) -> List[str]:
        texts = [str(t) for t in batch]
        scores = self.decision_function(texts)
        return [LABELS[1] if s > 0 else LABELS[0] for s in scores]


class NewsClassifier(Model):
    pass


def get_model() -> Model:
    return Model()
