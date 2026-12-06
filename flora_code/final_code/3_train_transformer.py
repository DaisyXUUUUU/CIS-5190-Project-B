"""Step 3: fine-tune one BERT-family transformer (GPU recommended: Colab T4 ~10 min each; MiniLM also runs on CPU ~25 min).

    python 3_train_transformer.py minilm|electra|bert [--pretrained DIR]      # -> parts/<name>.pt

1. Get the pretrained model (Hugging Face download, or a local folder with config.json, vocab.txt, model.safetensors)
   and convert it to our pure-PyTorch implementation (lib/build.py fills lib/model_template.py). If `transformers` is
   installed, the converted encoder is checked against Hugging Face (identical token ids, max diff < 1e-4).
2. Fine-tune on data/train_v15_weighted.csv: mean pooling + linear head, 2 epochs, batch 32, AdamW (lr 5e-5, head lr 1e-3,
   weight decay 0.01), 6% warmup + linear decay, gradient clipping 1.0, cross-entropy with class balancing x sample
   weights, fp16 autocast on GPU, seed 0. Weights are saved in fp16.
"""
import argparse
import csv
import math
import os
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = {"minilm": "sentence-transformers/all-MiniLM-L6-v2",
        "electra": "google/electra-base-discriminator",
        "bert": "google-bert/bert-base-uncased"}
ap = argparse.ArgumentParser()
ap.add_argument("name", choices=list(REPO))
ap.add_argument("--pretrained", help="local folder instead of downloading from Hugging Face")
ap.add_argument("--limit", type=int, default=0, help="train on the first N rows only (smoke test)")
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", flush=True)

# 1. pretrained weights -> our implementation
src = args.pretrained
if not src:
    from huggingface_hub import hf_hub_download
    src = os.path.join(HERE, "pretrained", args.name)
    os.makedirs(src, exist_ok=True)
    for f in ["config.json", "vocab.txt"]:
        shutil.copy(hf_hub_download(REPO[args.name], f), src)
    try:
        shutil.copy(hf_hub_download(REPO[args.name], "model.safetensors"), src)
    except Exception:
        shutil.copy(hf_hub_download(REPO[args.name], "pytorch_model.bin"), src)
build_dir = os.path.join(HERE, "build", args.name)
subprocess.run([sys.executable, os.path.join(HERE, "lib", "build.py"), src, build_dir], check=True)
sys.path.insert(0, build_dir)
from model import Model  # noqa: E402  (the model.py just generated for this transformer)

INIT = torch.load(os.path.join(build_dir, "init_state.pt"))
try:
    from transformers import AutoModel, BertTokenizer
    hf = AutoModel.from_pretrained(src).eval()
    tok = BertTokenizer(os.path.join(src, "vocab.txt"), do_lower_case=True)
    m = Model(); m.load_state_dict(INIT); m.eval()
    texts = ["trump signs executive order on tariffs", "nfl stars celebrities predict chiefs vs eagles super bowl"]
    ids, mask = m.tokenizer().encode(texts)
    enc = tok(texts, padding=True, return_tensors="pt")
    with torch.no_grad():
        a = m.encode(ids, mask)
        h = hf(**enc).last_hidden_state
        k = enc["attention_mask"].unsqueeze(-1).float()
        b = (h * k).sum(1) / k.sum(1)
    diff = (a - b).abs().max().item()
    print(f"check vs Hugging Face: tokens identical {torch.equal(ids, enc['input_ids'])}, max diff {diff:.2e}", flush=True)
    assert torch.equal(ids, enc["input_ids"]) and diff < 1e-4
    del hf
except ImportError:
    print("transformers not installed: skipping the Hugging Face check", flush=True)

# 2. fine-tune
rows = [(r["headline"], int(r["label"]), float(r["weight"]))
        for r in csv.DictReader(open(os.path.join(HERE, "data", "train_v15_weighted.csv"), encoding="utf-8"))]
if args.limit:
    rows = rows[: args.limit]
EPOCHS, LR, HEAD_LR, BS, SEED = 2, 5e-5, 1e-3, 32, 0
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
out = os.path.join(HERE, "parts", f"{args.name}.pt")
torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in model.cpu().state_dict().items()}, out)
print("saved", out)
