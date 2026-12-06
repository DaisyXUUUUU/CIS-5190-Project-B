"""Colab GPU run on the v3 data (2024+ only). usage: python run_v3.py electra|bert
1. download + convert the pretrained model (pure PyTorch), sanity-check against HF transformers
2. train on data/train_2024plus_holdout.csv (2 epochs, lr 5e-5), save scores on val_2025 / val_late
3. train on data/train_2024plus_full.csv (2 epochs, lr 5e-5), save fp16 weights
"""
import csv, math, os, random, shutil, sys, time
import numpy as np, torch, torch.nn.functional as F
from huggingface_hub import hf_hub_download

NAME = sys.argv[1]
REPO = {'electra': 'google/electra-base-discriminator', 'bert': 'google-bert/bert-base-uncased'}[NAME]
OUT = f'results_v3/{NAME}'; os.makedirs(OUT, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else '', flush=True)

src = f'pretrained/{NAME}'; os.makedirs(src, exist_ok=True)
for f in ['config.json', 'vocab.txt']:
    shutil.copy(hf_hub_download(REPO, f), src)
try:
    shutil.copy(hf_hub_download(REPO, 'model.safetensors'), src)
except Exception:
    shutil.copy(hf_hub_download(REPO, 'pytorch_model.bin'), src)
os.system(f'python build.py {src} build_{NAME}')
sys.path.insert(0, f'build_{NAME}')
from model import Model

from transformers import AutoModel, BertTokenizer
hf = AutoModel.from_pretrained(src).eval(); tok = BertTokenizer(f'{src}/vocab.txt', do_lower_case=True)
m = Model(); m.load_state_dict(torch.load(f'build_{NAME}/init_state.pt')); m.eval()
texts = ['trump signs executive order on tariffs', 'nfl stars celebrities predict chiefs vs eagles super bowl']
ids, mask = m.tokenizer().encode(texts); enc = tok(texts, padding=True, return_tensors='pt')
with torch.no_grad():
    a = m.encode(ids, mask); h = hf(**enc).last_hidden_state; k = enc['attention_mask'].unsqueeze(-1).float(); b = (h * k).sum(1) / k.sum(1)
diff = (a - b).abs().max().item(); print(f'sanity: tokens identical {torch.equal(ids, enc["input_ids"])}, max diff {diff:.2e}', flush=True)
assert torch.equal(ids, enc['input_ids']) and diff < 1e-4
del hf

rd = lambda p: [(r['headline'], int(r['label'])) for r in csv.DictReader(open(p, encoding='utf-8'))]

@torch.no_grad()
def scores(model, va):
    model.eval(); out = []
    for i in range(0, len(va), 256):
        with torch.autocast('cuda', dtype=torch.float16, enabled=dev == 'cuda'):
            lg = model.logits([d[0] for d in va[i:i + 256]]).float()
        out.append((lg[:, 1] - lg[:, 0]).cpu())
    return torch.cat(out).numpy()

def train(tr, epochs=2, lr=5e-5, seed=0, bs=32, head_lr=1e-3):
    torch.manual_seed(seed); rng = random.Random(seed)
    model = Model(); model.load_state_dict(torch.load(f'build_{NAME}/init_state.pt')); model.to(dev)
    head = [p for n, p in model.named_parameters() if n.startswith('classifier')]
    body = [p for n, p in model.named_parameters() if not n.startswith('classifier')]
    opt = torch.optim.AdamW([{'params': body, 'lr': lr}, {'params': head, 'lr': head_lr}], weight_decay=0.01)
    steps = epochs * math.ceil(len(tr) / bs); warm = int(0.06 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / (steps - warm)))
    scaler = torch.amp.GradScaler('cuda', enabled=dev == 'cuda')
    y = np.array([d[1] for d in tr]); cw = torch.tensor([len(y) / (2 * (y == 0).sum()), len(y) / (2 * (y == 1).sum())], dtype=torch.float32, device=dev)
    for ep in range(epochs):
        model.train(); idx = list(range(len(tr))); rng.shuffle(idx); t0 = time.time()
        for i in range(0, len(idx), bs):
            b = [tr[j] for j in idx[i:i + bs]]
            with torch.autocast('cuda', dtype=torch.float16, enabled=dev == 'cuda'):
                loss = F.cross_entropy(model.logits([d[0] for d in b]).float(), torch.tensor([d[1] for d in b], device=dev), weight=cw)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
        print(f'  epoch {ep + 1} ({time.time() - t0:.0f}s)', flush=True)
    return model

V = {'val_2025': rd('data/val_2025.csv'), 'val_late': rd('data/val_late.csv')}
tr = rd('data/train_2024plus_holdout.csv'); print(f'{NAME}: holdout training on {len(tr)}', flush=True)
model = train(tr)
for vn, v in V.items():
    s = scores(model, v); np.save(f'{OUT}/scores_{vn}.npy', s)
    print(f'  {vn}: acc {np.mean((s > 0) == np.array([d[1] for d in v])):.4f}', flush=True)
del model; torch.cuda.empty_cache()
full = rd('data/train_2024plus_full.csv'); print(f'{NAME}: final training on {len(full)}', flush=True)
model = train(full).cpu()
torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}, f'{OUT}/{NAME}_v3_full_fp16.pt')
print('done:', OUT)
