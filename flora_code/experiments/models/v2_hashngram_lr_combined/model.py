"""Project B model v2: v1 features (hashed n-gram LR) trained on old + new crawled links; predict() returns ints
(0 = FoxNews, 1 = NBC) instead of label strings, so the backend's label-name mapping can't bite.

Why hashing: the leaderboard loads model.pt as a state_dict and silently skips any
tensor whose shape doesn't match. A learned vocabulary would change shape; a fixed
hash space keeps every parameter's shape fixed at __init__, so loading always works.
"""
from __future__ import annotations

import math
import re
import zlib
from typing import Any, Iterable, List

import torch
from torch import nn

LABELS = ["FoxNews", "NBC"]
N_BUCKETS = 2 ** 18
CHAR_NGRAMS = (3, 4, 5)

_SPLIT = re.compile(r"[/\-_.?=&]+")
_ID = re.compile(r"(rcna|ncna|n)\d{3,}$")


def _h(token: str) -> int:
    # deterministic across runs and machines (Python's hash() is not)
    return zlib.crc32(token.encode("utf-8")) % N_BUCKETS


def extract_tokens(path: str) -> List[str]:
    path = (path or "/").lower()
    segs = [s for s in path.strip("/").split("/") if s]
    words = [w for w in _SPLIT.split(path) if w]
    toks: List[str] = []
    # word unigrams and bigrams
    toks += ["w:" + w for w in words]
    toks += ["b:" + a + "|" + b for a, b in zip(words, words[1:])]
    # section structure
    if segs:
        toks.append("sec0:" + segs[0])
    if len(segs) > 1:
        toks.append("sec01:" + segs[0] + "/" + segs[1])
    toks.append("depth:" + str(len(segs)))
    # format cues
    last = segs[-1] if segs else ""
    if _ID.search(last.split("-")[-1] if last else ""):
        toks.append("fmt:id_suffix")
    toks.append("fmt:nwords_bin:" + str(min(len(words) // 3, 10)))
    if any(ch.isdigit() for ch in path):
        toks.append("fmt:has_digit")
    # character n-grams over the whole path
    padded = " " + path + " "
    for n in CHAR_NGRAMS:
        toks += ["c" + str(n) + ":" + padded[i : i + n] for i in range(len(padded) - n + 1)]
    return toks


def featurize(paths: Iterable[str]) -> torch.Tensor:
    """Sparse-ish bag of hashed tokens -> dense (B, N_BUCKETS) tensor, log-scaled, L2-normalized."""
    paths = list(paths)
    rows, cols, vals = [], [], []
    for i, p in enumerate(paths):
        counts: dict[int, float] = {}
        for t in extract_tokens(p):
            j = _h(t)
            counts[j] = counts.get(j, 0.0) + 1.0
        norm = math.sqrt(sum(math.log1p(c) ** 2 for c in counts.values())) or 1.0
        for j, c in counts.items():
            rows.append(i)
            cols.append(j)
            vals.append(math.log1p(c) / norm)
    idx = torch.tensor([rows, cols], dtype=torch.long)
    v = torch.tensor(vals, dtype=torch.float32)
    return torch.sparse_coo_tensor(idx, v, (len(paths), N_BUCKETS)).coalesce()


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(N_BUCKETS, len(LABELS))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        if feats.is_sparse:
            return torch.sparse.mm(feats, self.linear.weight.t()) + self.linear.bias
        return self.linear(feats)

    @torch.no_grad()
    def predict(self, batch: Iterable[Any]) -> List[int]:
        batch = [str(x) for x in batch]
        if not batch:
            return []
        logits = self.forward(featurize(batch))
        return logits.argmax(dim=-1).tolist()  # 0 = FoxNews, 1 = NBC


def get_model() -> Model:
    return Model()
