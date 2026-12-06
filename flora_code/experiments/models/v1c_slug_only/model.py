"""Project B model v1c: hashed n-gram LR on the LAST path segment only (the headline slug).
No section, depth or ID-format features, so it cannot use the /select/ + ID shortcut.
predict() returns ints (0 = FoxNews, 1 = NBC).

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


def slug_of(path: str) -> str:
    segs = [x for x in (path or "/").lower().split("?")[0].strip("/").split("/") if x]
    return segs[-1] if segs else ""


def extract_tokens(path: str) -> List[str]:
    slug = slug_of(path)
    slug = _ID.sub("", slug).strip("-")          # drop rcna123456-style IDs
    words = [w for w in _SPLIT.split(slug) if w and not w.isdigit()]
    toks: List[str] = ["w:" + w for w in words]
    toks += ["b:" + a + "|" + b for a, b in zip(words, words[1:])]
    padded = " " + " ".join(words) + " "
    for n in CHAR_NGRAMS:
        toks += ["c" + str(n) + ":" + padded[i : i + n] for i in range(len(padded) - n + 1)]
    return toks or ["empty"]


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
