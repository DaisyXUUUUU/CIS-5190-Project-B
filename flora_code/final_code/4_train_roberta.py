"""Step 4: fine-tune RoBERTa-base (GPU recommended: Colab T4 ~10 min).

    python 4_train_roberta.py        # -> parts/roberta.pt

RoBERTa uses its own byte-level BPE tokenizer, implemented in pure Python in lib/roberta_model.py (identical token
ids to Hugging Face on 63,642 headlines). The pretrained weights are loaded from Hugging Face `transformers` (training
only; the submission does not need it) and checked against Hugging Face (max diff < 1e-4).
Fine-tuning: same as step 3 except lr 3e-5 (RoBERTa is usually fine-tuned with a lower lr than BERT/ELECTRA).
"""
import argparse
import csv
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
from roberta_model import Model, roberta_encode  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=0, help="train on the first N rows only (smoke test)")
ap.add_argument("--pretrained", default="FacebookAI/roberta-base")
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", flush=True)

from transformers import RobertaModel, RobertaTokenizer  # noqa: E402
hf = RobertaModel.from_pretrained(args.pretrained, add_pooling_layer=False).eval()
torch.manual_seed(0)
init = Model()
own = init.state_dict()
sd = {k: v for k, v in hf.state_dict().items() if k in own and v.shape == own[k].shape}
miss = [k for k in own if k not in sd and not k.startswith("classifier")]
assert not miss, f"not loaded: {miss[:5]}"
init.load_state_dict(sd, strict=False); init.eval()
INIT = {k: v.clone() for k, v in init.state_dict().items()}
tok = RobertaTokenizer.from_pretrained(args.pretrained)
texts = ["trump signs executive order on tariffs", "nfl stars celebrities predict chiefs vs eagles super bowl"]
ids, mask = roberta_encode(init.bpe(), texts)
enc = tok(texts, padding=True, return_tensors="pt")
with torch.no_grad():
    a = init.pooled(ids, mask)
    h = hf(**enc).last_hidden_state
    k = enc["attention_mask"].unsqueeze(-1).float()
    b = (h * k).sum(1) / k.sum(1)
diff = (a - b).abs().max().item()
print(f"check vs Hugging Face: tokens identical {torch.equal(ids, enc['input_ids'])}, max diff {diff:.2e}", flush=True)
assert torch.equal(ids, enc["input_ids"]) and diff < 1e-4
del hf, init

rows = [(r["headline"], int(r["label"]), float(r["weight"]))
        for r in csv.DictReader(open(os.path.join(HERE, "data", "train_v15_weighted.csv"), encoding="utf-8"))]
if args.limit:
    rows = rows[: args.limit]
EPOCHS, LR, HEAD_LR, BS, SEED = 2, 3e-5, 1e-3, 32, 0
torch.manual_seed(SEED); rng = random.Random(SEED)
model = Model(); model.load_state_dict(INIT); model.to(dev)
head = [p for n, p in model.named_parameters() if n.startswith("classifier")]
body = [p for n, p in model.named_parameters() if not n.startswith("classifier")]
opt = torch.optim.AdamW([{"params": body, "lr": LR}, {"params": head, "lr": HEAD_LR}], weight_decay=0.01)
steps = EPOCHS * math.ceil(len(rows) / BS); warm = max(1, int(0.06 * steps))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / (steps - warm)))
scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
y = np.array([d[1] for d in rows])
cw = torch.tensor([len(y) / (2 * (y == 0).sum()), len(y) / (2 * (y == 1).sum())], dtype=torch.float32, device=dev)
for ep in range(EPOCHS):
    model.train(); idx = list(range(len(rows))); rng.shuffle(idx); t0 = time.time(); tot = 0.0
    for i in range(0, len(idx), BS):
        b = [rows[j] for j in idx[i:i + BS]]
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            per = F.cross_entropy(model.logits([d[0] for d in b]).float(), torch.tensor([d[1] for d in b], device=dev),
                                  weight=cw, reduction="none")
        sw = torch.tensor([d[2] for d in b], device=dev, dtype=torch.float32)
        loss = (per * sw).sum() / sw.sum()
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
        tot += loss.item() * len(b)
    print(f"  epoch {ep + 1}: loss {tot / len(rows):.4f} ({time.time() - t0:.0f}s)", flush=True)

os.makedirs(os.path.join(HERE, "parts"), exist_ok=True)
out = os.path.join(HERE, "parts", "roberta.pt")
torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in model.cpu().state_dict().items()}, out)
print("saved", out)
