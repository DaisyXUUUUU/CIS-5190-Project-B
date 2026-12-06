"""Project B transformer model: fine-tuned BERT-family encoder on headline text, pure PyTorch.

The leaderboard has no `transformers` library, so this file implements the BERT encoder and the
WordPiece tokenizer itself. Parameter names match Hugging Face BERT, so pretrained weights load
directly. The WordPiece vocabulary is embedded below (zlib + base64).

Input: headline text from preprocess.py. Output: 0 = FoxNews, 1 = NBC.
"""
from __future__ import annotations

import base64
import math
import unicodedata
import zlib
from typing import Any, Iterable, List

import torch
import torch.nn.functional as F
from torch import nn

VOCAB_SIZE = __VOCAB_SIZE__
HIDDEN = __HIDDEN__
LAYERS = __LAYERS__
HEADS = __HEADS__
INTERMEDIATE = __INTERMEDIATE__
MAX_POS = __MAX_POS__
MAX_LEN = 40
_VOCAB_B64 = "__VOCAB_B64__"


# ---------------------------------------------------------------- tokenizer (BERT uncased WordPiece)
def _load_vocab():
    words = zlib.decompress(base64.b64decode(_VOCAB_B64)).decode("utf-8").split("\n")
    return {w: i for i, w in enumerate(words)}


def _is_punct(ch: str) -> bool:
    cp = ord(ch)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(ch).startswith("P")


def _basic_tokens(text: str) -> List[str]:
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    out, cur = [], []
    for ch in text:
        if ch.isspace():
            if cur:
                out.append("".join(cur)); cur = []
        elif _is_punct(ch):
            if cur:
                out.append("".join(cur)); cur = []
            out.append(ch)
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


class WordPiece:
    def __init__(self) -> None:
        self.vocab = _load_vocab()
        self.unk, self.cls, self.sep, self.pad = (self.vocab[t] for t in ("[UNK]", "[CLS]", "[SEP]", "[PAD]"))

    def word_ids(self, word: str) -> List[int]:
        if len(word) > 100:
            return [self.unk]
        ids, start = [], 0
        while start < len(word):
            end, found = len(word), None
            while start < end:
                piece = word[start:end] if start == 0 else "##" + word[start:end]
                if piece in self.vocab:
                    found = self.vocab[piece]
                    break
                end -= 1
            if found is None:
                return [self.unk]
            ids.append(found)
            start = end
        return ids

    def encode(self, texts: List[str]):
        rows = []
        for t in texts:
            ids = [i for w in _basic_tokens(t or "") for i in self.word_ids(w)][: MAX_LEN - 2]
            rows.append([self.cls] + ids + [self.sep])
        n = max(len(r) for r in rows)
        input_ids = torch.full((len(rows), n), self.pad, dtype=torch.long)
        mask = torch.zeros((len(rows), n), dtype=torch.long)
        for i, r in enumerate(rows):
            input_ids[i, : len(r)] = torch.tensor(r)
            mask[i, : len(r)] = 1
        return input_ids, mask


# ---------------------------------------------------------------- BERT encoder (HF parameter names)
class Embeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.word_embeddings = nn.Embedding(VOCAB_SIZE, HIDDEN)
        self.position_embeddings = nn.Embedding(MAX_POS, HIDDEN)
        self.token_type_embeddings = nn.Embedding(2, HIDDEN)
        self.LayerNorm = nn.LayerNorm(HIDDEN, eps=1e-12)

    def forward(self, ids):
        pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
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
            self.LayerNorm = nn.LayerNorm(d_out, eps=1e-12)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.self = SelfAttn()
        self.output = Dense(HIDDEN, HIDDEN, True)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = Attention()
        self.intermediate = Dense(HIDDEN, INTERMEDIATE, False)
        self.output = Dense(INTERMEDIATE, HIDDEN, True)

    def forward(self, x, bias):
        b, n, _ = x.shape
        a = self.attention.self
        split = lambda t: t.view(b, n, HEADS, HIDDEN // HEADS).transpose(1, 2)
        q, k, v = split(a.query(x)), split(a.key(x)), split(a.value(x))
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(HIDDEN // HEADS) + bias, dim=-1)
        ctx = (att @ v).transpose(1, 2).reshape(b, n, HIDDEN)
        o = self.attention.output
        x = o.LayerNorm(x + o.dense(ctx))
        h = F.gelu(self.intermediate.dense(x))
        return self.output.LayerNorm(x + self.output.dense(h))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.ModuleList([Layer() for _ in range(LAYERS)])


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embeddings = Embeddings()
        self.encoder = Encoder()
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(HIDDEN, 2)
        self._tok = None

    def tokenizer(self) -> WordPiece:
        if self._tok is None:
            self._tok = WordPiece()
        return self._tok

    def encode(self, ids, mask):
        x = self.embeddings(ids)
        bias = (1.0 - mask[:, None, None, :].float()) * -1e4
        for layer in self.encoder.layer:
            x = layer(x, bias)
        m = mask.unsqueeze(-1).float()
        return (x * m).sum(1) / m.sum(1).clamp(min=1.0)  # mean pooling

    def logits(self, texts: List[str]) -> torch.Tensor:
        ids, mask = self.tokenizer().encode(texts)
        dev = self.classifier.weight.device
        return self.classifier(self.dropout(self.encode(ids.to(dev), mask.to(dev))))

    @torch.no_grad()
    def predict(self, batch: Iterable[Any]) -> List[int]:
        texts = [str(x) if x is not None else "" for x in batch]
        if not texts:
            return []
        self.eval()
        return self.logits(texts).argmax(-1).tolist()


def get_model() -> Model:
    return Model()
