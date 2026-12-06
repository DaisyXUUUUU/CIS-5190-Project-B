"""Colab GPU run for one pretrained model (electra or bert).

1. download the pretrained model from Hugging Face, convert it with build.py (pure-PyTorch BERT + WordPiece)
2. sanity check against Hugging Face transformers (same tokens, same sentence embedding)
3. lr grid {2e-5, 3e-5, 5e-5} x up to 3 epochs on temporal holdouts A (val 2025+) and B (val 2024 H2);
   save validation scores after every epoch
4. pick (lr, epochs) by mean accuracy over A and B; train on all data; save fp16 weights
usage: python run.py electra|bert
"""
import csv, json, math, os, random, shutil, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

NAME = sys.argv[1]
REPO = {'electra': 'google/electra-base-discriminator', 'bert': 'google-bert/bert-base-uncased'}[NAME]
OUT = f'results/{NAME}'
os.makedirs(OUT, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else '')

# ---- 1. download + convert
src = f'pretrained/{NAME}'
os.makedirs(src, exist_ok=True)
for f in ['config.json', 'vocab.txt']:
    shutil.copy(hf_hub_download(REPO, f), src)
try:
    shutil.copy(hf_hub_download(REPO, 'model.safetensors'), src)
except Exception:
    shutil.copy(hf_hub_download(REPO, 'pytorch_model.bin'), src)
os.system(f'python build.py {src} build_{NAME}')
sys.path.insert(0, f'build_{NAME}')
from model import Model
from preprocess import headline_text, label_of

# ---- 2. sanity check
from transformers import AutoModel, BertTokenizer
hf = AutoModel.from_pretrained(src).eval()
tok = BertTokenizer(f'{src}/vocab.txt', do_lower_case=True)
m = Model(); m.load_state_dict(torch.load(f'build_{NAME}/init_state.pt')); m.eval()
texts = ['trump signs executive order on tariffs', 'nfl stars celebrities predict chiefs vs eagles super bowl']
ids, mask = m.tokenizer().encode(texts); enc = tok(texts, padding=True, return_tensors='pt')
with torch.no_grad():
    a = m.encode(ids, mask); h = hf(**enc).last_hidden_state; k = enc['attention_mask'].unsqueeze(-1).float(); b = (h * k).sum(1) / k.sum(1)
diff = (a - b).abs().max().item()
print(f'sanity: tokens identical {torch.equal(ids, enc["input_ids"])}, max diff {diff:.2e}')
assert torch.equal(ids, enc['input_ids']) and diff < 1e-4
del hf

# ---- data (same rules as the local scripts)
def load(path):
    seen, out = set(), []
    for r in csv.DictReader(open(path, newline='', encoding='utf-8')):
        h, lab = headline_text(r['url']), label_of(r['url'])
        if not lab or len(h.split()) < 3 or (h, lab) in seen: continue
        seen.add((h, lab)); out.append((h, int(lab == 'NBC'), r.get('origin', ''), (r.get('lastmod') or '')[:7]))
    return out
def split(data, lo, hi, seed=0):
    tr = [d for d in data if d[2] == 'provided' or (d[2] == 'scraped' and d[3] and d[3] < lo)]
    late = [d for d in data if d[2] == 'scraped' and lo <= d[3] < hi]
    rng = random.Random(seed); f = [d for d in late if d[1] == 0]; n = [d for d in late if d[1] == 1]; kk = min(len(f), len(n))
    return tr, rng.sample(f, kk) + rng.sample(n, kk)
data = load('data/train_full.csv')
SPL = {'A': split(data, '2025-01', '9999'), 'B': split(data, '2024-07', '2025-01')}

@torch.no_grad()
def scores(model, va):
    model.eval(); out = []
    for i in range(0, len(va), 256):
        with torch.autocast('cuda', dtype=torch.float16, enabled=dev == 'cuda'):
            lg = model.logits([d[0] for d in va[i:i + 256]]).float()
        out.append((lg[:, 1] - lg[:, 0]).cpu())
    return torch.cat(out).numpy()

def train(tr, epochs, lr, va=None, seed=0, bs=32, head_lr=1e-3):
    torch.manual_seed(seed); rng = random.Random(seed)
    model = Model(); model.load_state_dict(torch.load(f'build_{NAME}/init_state.pt')); model.to(dev)
    head = [p for n, p in model.named_parameters() if n.startswith('classifier')]
    body = [p for n, p in model.named_parameters() if not n.startswith('classifier')]
    opt = torch.optim.AdamW([{'params': body, 'lr': lr}, {'params': head, 'lr': head_lr}], weight_decay=0.01)
    steps = epochs * math.ceil(len(tr) / bs); warm = int(0.06 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / (steps - warm)))
    scaler = torch.amp.GradScaler('cuda', enabled=dev == 'cuda')
    y = np.array([d[1] for d in tr]); cw = torch.tensor([len(y) / (2 * (y == 0).sum()), len(y) / (2 * (y == 1).sum())], dtype=torch.float32, device=dev)
    per_epoch = []
    for ep in range(epochs):
        model.train(); idx = list(range(len(tr))); rng.shuffle(idx); t0 = time.time()
        for i in range(0, len(idx), bs):
            b = [tr[j] for j in idx[i:i + bs]]
            with torch.autocast('cuda', dtype=torch.float16, enabled=dev == 'cuda'):
                loss = F.cross_entropy(model.logits([d[0] for d in b]).float(), torch.tensor([d[1] for d in b], device=dev), weight=cw)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
        msg = f'  epoch {ep + 1} ({time.time() - t0:.0f}s)'
        if va is not None:
            s = scores(model, va); acc = float(np.mean((s > 0) == np.array([d[1] for d in va])))
            per_epoch.append((acc, s)); msg += f' val acc {acc:.4f}'
        print(msg, flush=True)
    return model, per_epoch

# ---- 3. grid on both holdouts (lr schedule assumes 3 epochs; per-epoch scores recorded)
results = {}
for lr in [2e-5, 3e-5, 5e-5]:
    for sp_name, (tr, va) in SPL.items():
        print(f'{NAME} lr={lr} holdout {sp_name}: train {len(tr)} val {len(va)}', flush=True)
        _, pe = train(tr, 3, lr, va)
        for ep, (acc, s) in enumerate(pe, 1):
            results[f'{lr}|{sp_name}|{ep}'] = acc
            np.save(f'{OUT}/scores_{sp_name}_lr{lr}_ep{ep}.npy', s)
        json.dump(results, open(f'{OUT}/grid.json', 'w'), indent=1)
for sp_name, (tr, va) in SPL.items():
    np.save(f'{OUT}/labels_{sp_name}.npy', np.array([d[1] for d in va]))

# ---- 4. pick config by mean(A, B); final run on all data with that many epochs
best = max(((lr, ep) for lr in [2e-5, 3e-5, 5e-5] for ep in [1, 2, 3]),
           key=lambda c: results[f'{c[0]}|A|{c[1]}'] + results[f'{c[0]}|B|{c[1]}'])
print('grid (lr, epochs): mean of A and B')
for lr in [2e-5, 3e-5, 5e-5]:
    print('  ', lr, [round((results[f'{lr}|A|{e}'] + results[f'{lr}|B|{e}']) / 2, 4) for e in [1, 2, 3]])
print('best', best, flush=True)
final, _ = train(data, best[1], best[0])
final.cpu()
sd = {k: (v.half() if v.is_floating_point() else v) for k, v in final.state_dict().items()}
torch.save(sd, f'{OUT}/{NAME}_full_fp16.pt')
json.dump({'best_lr': best[0], 'best_epochs': best[1], 'grid': results}, open(f'{OUT}/summary.json', 'w'), indent=1)
print('done:', OUT)
