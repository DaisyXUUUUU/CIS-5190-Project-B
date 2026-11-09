"""Step 2: fine-tune RoBERTa-base on the headlines (needs `transformers`; GPU / Apple MPS recommended).

  python3 train_roberta.py --data ../data/train_full_v3.csv            # -> roberta_ft/, roberta_holdout.npz

Setup: roberta-base + its standard classification head, max 48 tokens, batch 32, AdamW
lr 2e-5, weight decay 0.01, 6% linear warmup then linear decay, 3 epochs, weighted cross-entropy
(old links weight 0.3, see data_split.py). Trained on everything except the holdout; after
each epoch the holdout accuracy is printed and the best epoch is kept.
Why RoBERTa: its pre-training data includes a large news corpus (CC-News), and its byte-level
BPE tokenizer differs from the BERT-family models in model_v0, so the two can complement
each other in an ensemble later.
"""
from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, RobertaForSequenceClassification, get_linear_schedule_with_warmup

from data_split import DEFAULT_DATA, HERE, load

MAX_LEN = 48


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def scores(model, tok, texts, dev, bs=256):
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(dev)
        lg = model(**enc).logits.float()
        out.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--base", default="roberta-base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--limit", type=int, default=0, help="train on only N rows (quick smoke test)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)

    d = load(args.data)
    tr, ho = d[~d.holdout], d[d.holdout]
    if args.limit:
        tr = tr.sample(args.limit, random_state=args.seed)
    texts, ys, ws = tr.text.tolist(), tr.y.values, tr.weight.values
    ho_texts, ho_y = ho.text.tolist(), ho.y.values
    dev = device()
    print(f"device {dev}; train {len(tr)}, holdout {len(ho)}; {vars(args)}")

    tok = AutoTokenizer.from_pretrained(args.base)
    model = RobertaForSequenceClassification.from_pretrained(args.base, num_labels=2).to(dev)
    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=args.lr)
    steps = args.epochs * math.ceil(len(texts) / args.batch)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * steps), steps)

    out_dir = os.path.join(HERE, "roberta_ft")
    best = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(texts))
        t0, run = time.time(), 0.0
        for k, i in enumerate(range(0, len(order), args.batch), 1):
            idx = order[i:i + args.batch]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(dev)
            y = torch.tensor(ys[idx], device=dev)
            w = torch.tensor(ws[idx], dtype=torch.float32, device=dev)
            loss = (F.cross_entropy(model(**enc).logits.float(), y, reduction="none") * w).sum() / w.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            run += loss.item()
            if k % 200 == 0:
                print(f"  epoch {ep} step {k}/{math.ceil(len(order) / args.batch)} loss {run / 200:.4f} ({time.time() - t0:.0f}s)", flush=True)
                run = 0.0
        s = scores(model, tok, ho_texts, dev)
        acc = ((s > 0) == ho_y).mean()
        print(f"epoch {ep}: holdout accuracy {acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if acc > best:
            best = acc
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
            np.savez(os.path.join(HERE, "roberta_holdout.npz"), holdout_url=ho.url.values, holdout_score=s,
                     holdout_y=ho_y, epoch=ep)
            print(f"  saved best so far -> {out_dir}")
    print(f"best holdout accuracy {best:.4f}")


if __name__ == "__main__":
    main()
