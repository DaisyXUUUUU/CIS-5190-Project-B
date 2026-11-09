"""Project B model_v1: fine-tuned RoBERTa-base + NB-SVM, combined by a stacking logistic regression.

  score = A * RoBERTa(NBC - Fox logit) + B * NB-SVM score + C        (> 0 -> NBC)

- RoBERTa-base (12 layers, 768-d), fine-tuned on headline text. The leaderboard has no
  `transformers`, so the encoder and the byte-level BPE tokenizer are written in plain PyTorch
  and Python here (parameter names follow Hugging Face, so a fine-tuned checkpoint loads as is).
  The tokenizer vocabulary and merges are embedded below by build_model.py.
- NB-SVM: logistic regression on naive-Bayes-scaled binary features (hashed word 1-2 grams +
  char_wb 2-5 grams); the NB ratio is folded into one weight vector.
- A, B, C are fitted on a held-out part of url_train.csv (see train_roberta.py / build_model.py).

Input: headline text from preprocess.py. Output: 0 = FoxNews, 1 = NBC.
"""
from __future__ import annotations

import base64
import json
import math
import re
import zlib
from typing import Any, Iterable, List

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import HashingVectorizer
from torch import nn

VOCAB_SIZE = 50265
MAX_POS = 514
MAX_LEN = 48
HIDDEN, LAYERS, HEADS, INTER = 768, 12, 12, 3072
N_WORD = 2 ** 20
N_CHAR = 2 ** 20

_VOCAB_B64 = None   # filled in by build_model.py (zlib + base64 of vocab.json)
_MERGES_B64 = None  # filled in by build_model.py (zlib + base64 of merges.txt)


# ---------------------------------------------------------------- byte-level BPE (RoBERTa / GPT-2)
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


# GPT-2 pre-tokenizer; \p{L} / \p{N} written with the standard `re` module.
_PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+""")


class ByteBPE:
    def __init__(self) -> None:
        self.encoder = json.loads(zlib.decompress(base64.b64decode(_VOCAB_B64)).decode("utf-8"))
        merges = zlib.decompress(base64.b64decode(_MERGES_B64)).decode("utf-8").split("\n")
        merges = [tuple(m.split()) for m in merges if m and not m.startswith("#version")]
        self.ranks = {m: i for i, m in enumerate(merges)}
        self.byte_enc = _bytes_to_unicode()
        self.cache = {}
        self.bos, self.eos, self.pad, self.unk = (self.encoder[t] for t in ("<s>", "</s>", "<pad>", "<unk>"))

    def _bpe(self, token: str) -> List[str]:
        if token in self.cache:
            return self.cache[token]
        word = list(token)
        while len(word) > 1:
            pairs = [(self.ranks.get((a, b), math.inf), i) for i, (a, b) in enumerate(zip(word, word[1:]))]
            rank, j = min(pairs)
            if rank == math.inf:
                break
            a, b = word[j], word[j + 1]
            out, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(word[i])
                    i += 1
            word = out
        self.cache[token] = word
        return word

    def ids(self, text: str) -> List[int]:
        out = []
        for tok in _PAT.findall(text):
            tok = "".join(self.byte_enc[b] for b in tok.encode("utf-8"))
            out.extend(self.encoder.get(p, self.unk) for p in self._bpe(tok))
        return out

    def encode(self, texts: List[str]):
        rows = [[self.bos] + self.ids(t or "")[: MAX_LEN - 2] + [self.eos] for t in texts]
        n = max(len(r) for r in rows)
        input_ids = torch.full((len(rows), n), self.pad, dtype=torch.long)
        mask = torch.zeros((len(rows), n), dtype=torch.long)
        for i, r in enumerate(rows):
            input_ids[i, : len(r)] = torch.tensor(r)
            mask[i, : len(r)] = 1
        return input_ids, mask


# ---------------------------------------------------------------- RoBERTa encoder (HF parameter names)
class Embeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.word_embeddings = nn.Embedding(VOCAB_SIZE, HIDDEN)
        self.position_embeddings = nn.Embedding(MAX_POS, HIDDEN)
        self.token_type_embeddings = nn.Embedding(1, HIDDEN)
        self.LayerNorm = nn.LayerNorm(HIDDEN, eps=1e-5)

    def forward(self, ids, mask):
        pos = torch.cumsum(mask, dim=1) * mask + 1  # RoBERTa: positions start at padding_idx + 1 = 2
        x = self.word_embeddings(ids) + self.position_embeddings(pos) + self.token_type_embeddings(torch.zeros_like(ids))
        return self.LayerNorm(x)


class SelfAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.query, self.key, self.value = nn.Linear(HIDDEN, HIDDEN), nn.Linear(HIDDEN, HIDDEN), nn.Linear(HIDDEN, HIDDEN)


class Dense(nn.Module):
    def __init__(self, d_in, d_out, ln):
        super().__init__()
        self.dense = nn.Linear(d_in, d_out)
        if ln:
            self.LayerNorm = nn.LayerNorm(d_out, eps=1e-5)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.self = SelfAttn()
        self.output = Dense(HIDDEN, HIDDEN, True)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = Attention()
        self.intermediate = Dense(HIDDEN, INTER, False)
        self.output = Dense(INTER, HIDDEN, True)

    def forward(self, x, bias):
        b, n, _ = x.shape
        d = HIDDEN // HEADS
        a = self.attention.self
        split = lambda t: t.view(b, n, HEADS, d).transpose(1, 2)
        q, k, v = split(a.query(x)), split(a.key(x)), split(a.value(x))
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d) + bias, dim=-1)
        ctx = (att @ v).transpose(1, 2).reshape(b, n, HIDDEN)
        o = self.attention.output
        x = o.LayerNorm(x + o.dense(ctx))
        h = F.gelu(self.intermediate.dense(x))
        return self.output.LayerNorm(x + self.output.dense(h))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.ModuleList([Layer() for _ in range(LAYERS)])


class Roberta(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = Embeddings()
        self.encoder = Encoder()


class Head(nn.Module):
    """RobertaClassificationHead: <s> token -> dense -> tanh -> out_proj."""

    def __init__(self):
        super().__init__()
        self.dense = nn.Linear(HIDDEN, HIDDEN)
        self.out_proj = nn.Linear(HIDDEN, 2)


class RobertaClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.roberta = Roberta()
        self.classifier = Head()

    def score(self, ids, mask):
        x = self.roberta.embeddings(ids, mask)
        bias = (1.0 - mask[:, None, None, :].float()) * -1e4
        for layer in self.roberta.encoder.layer:
            x = layer(x, bias)
        h = torch.tanh(self.classifier.dense(x[:, 0]))
        lg = self.classifier.out_proj(h)
        return (lg[:, 1] - lg[:, 0]).double().numpy()


# ---------------------------------------------------------------- NB-SVM (hashed features)
def nbsvm_features(texts: List[str]) -> sp.csr_matrix:
    word = HashingVectorizer(n_features=N_WORD, ngram_range=(1, 2), token_pattern=r"\S+", alternate_sign=False, norm=None, binary=True)
    char = HashingVectorizer(n_features=N_CHAR, analyzer="char_wb", ngram_range=(2, 5), alternate_sign=False, norm=None, binary=True)
    return sp.hstack([word.transform(texts), char.transform(texts)]).tocsr().astype(np.float64)


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rob = RobertaClassifier()
        self.nb_weight = nn.Parameter(torch.zeros(N_WORD + N_CHAR))
        self.nb_bias = nn.Parameter(torch.zeros(1))
        self.stack = nn.Parameter(torch.tensor([1.0, 0.0, 0.0]))  # A (RoBERTa), B (NB-SVM), C (bias)
        self._tok = None

    def tokenizer(self) -> ByteBPE:
        if self._tok is None:
            self._tok = ByteBPE()
        return self._tok

    def roberta_score(self, texts: List[str]) -> np.ndarray:
        ids, mask = self.tokenizer().encode(texts)
        return self.rob.score(ids, mask)

    def nbsvm_score(self, texts: List[str]) -> np.ndarray:
        return nbsvm_features(texts) @ self.nb_weight.detach().double().numpy() + float(self.nb_bias)

    @torch.no_grad()
    def predict(self, batch: Iterable[Any]) -> List[int]:
        texts = [str(x) if x is not None else "" for x in batch]
        if not texts:
            return []
        self.eval()
        a, b, c = (float(v) for v in self.stack)
        s = a * self.roberta_score(texts) + b * self.nbsvm_score(texts) + c
        return (s > 0).astype(int).tolist()


def get_model() -> Model:
    return Model()
