"""Colab GPU run for v15: RoBERTa-base (pure PyTorch, roberta_model.py).
usage: python run_v15.py [--skip-holdout]
1. load FacebookAI/roberta-base into our own implementation, sanity-check against HF transformers
2. holdout run: train on data/train_2024plus_holdout.csv (same setup as the v3 ELECTRA/BERT holdout runs),
   save scores on val_2025 / val_late  -> quality check vs ELECTRA (0.901 / 0.909) + score scale for the ensemble
3. final run: train on data/train_v14_weighted.csv (weighted loss, same as v14), save fp16 weights
"""
import csv, math, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
from roberta_model import Model, roberta_encode

LR, EPOCHS, BS = 3e-5, 2, 32            # RoBERTa is usually fine-tuned with a lower lr than BERT/ELECTRA (5e-5)
OUT = 'results_v15/roberta'; os.makedirs(OUT, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else '', flush=True)

from transformers import RobertaModel, RobertaTokenizer
hf = RobertaModel.from_pretrained('FacebookAI/roberta-base', add_pooling_layer=False).eval()
torch.manual_seed(0); init = Model()
own = init.state_dict()
sd = {k: v for k, v in hf.state_dict().items() if k in own and v.shape == own[k].shape}
miss = [k for k in own if k not in sd and not k.startswith('classifier')]
assert not miss, f'not loaded: {miss[:5]}'
init.load_state_dict(sd, strict=False); init.eval()
INIT = {k: v.clone() for k, v in init.state_dict().items()}
tok = RobertaTokenizer.from_pretrained('FacebookAI/roberta-base')
texts = ['trump signs executive order on tariffs', 'nfl stars celebrities predict chiefs vs eagles super bowl']
ids, mask = roberta_encode(init.bpe(), texts); enc = tok(texts, padding=True, return_tensors='pt')
with torch.no_grad():
    a = init.pooled(ids, mask); h = hf(**enc).last_hidden_state; k = enc['attention_mask'].unsqueeze(-1).float(); b = (h * k).sum(1) / k.sum(1)
diff = (a - b).abs().max().item(); print(f'sanity: tokens identical {torch.equal(ids, enc["input_ids"])}, max diff {diff:.2e}', flush=True)
assert torch.equal(ids, enc['input_ids']) and diff < 1e-4
del hf, init

rd = lambda p: [(r['headline'], int(r['label']), float(r.get('weight') or 1.0)) for r in csv.DictReader(open(p, encoding='utf-8'))]

@torch.no_grad()
def scores(model, va):
    model.eval(); out = []
    for i in range(0, len(va), 256):
        with torch.autocast('cuda', dtype=torch.float16, enabled=dev == 'cuda'):
            lg = model.logits([d[0] for d in va[i:i + 256]]).float()
        out.append((lg[:, 1] - lg[:, 0]).cpu())
    return torch.cat(out).numpy()

def train(tr, weighted, seed=0, head_lr=1e-3):
    torch.manual_seed(seed); rng = random.Random(seed)
    model = Model(); model.load_state_dict(INIT); model.to(dev)
    head = [p for n, p in model.named_parameters() if n.startswith('classifier')]
    body = [p for n, p in model.named_parameters() if not n.startswith('classifier')]
    opt = torch.optim.AdamW([{'params': body, 'lr': LR}, {'params': head, 'lr': head_lr}], weight_decay=0.01)
    steps = EPOCHS * math.ceil(len(tr) / BS); warm = int(0.06 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / (steps - warm)))
    scaler = torch.amp.GradScaler('cuda', enabled=dev == 'cuda')
    y = np.array([d[1] for d in tr]); cw = torch.tensor([len(y) / (2 * (y == 0).sum()), len(y) / (2 * (y == 1).sum())], dtype=torch.float32, device=dev)
    for ep in range(EPOCHS):
        model.train(); idx = list(range(len(tr))); rng.shuffle(idx); t0 = time.time(); tot = 0.0
        for i in range(0, len(idx), BS):
            b = [tr[j] for j in idx[i:i + BS]]
            with torch.autocast('cuda', dtype=torch.float16, enabled=dev == 'cuda'):
                per = F.cross_entropy(model.logits([d[0] for d in b]).float(), torch.tensor([d[1] for d in b], device=dev), weight=cw, reduction='none')
            if weighted:
                sw = torch.tensor([d[2] for d in b], device=dev, dtype=torch.float32); loss = (per * sw).sum() / sw.sum()
            else:
                loss = per.mean()
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(b)
        print(f'  epoch {ep + 1}: loss {tot / len(tr):.4f} ({time.time() - t0:.0f}s)', flush=True)
    return model

if '--skip-holdout' not in sys.argv:
    V = {'val_2025': rd('data/val_2025.csv'), 'val_late': rd('data/val_late.csv')}
    tr = rd('data/train_2024plus_holdout.csv'); print(f'roberta: holdout training on {len(tr)}', flush=True)
    model = train(tr, weighted=False)
    for vn, v in V.items():
        s = scores(model, v); np.save(f'{OUT}/scores_{vn}.npy', s)
        print(f'  {vn}: acc {np.mean((s > 0) == np.array([d[1] for d in v])):.4f}   (ELECTRA was 0.901 / 0.909)', flush=True)
    del model; torch.cuda.empty_cache()

full = rd('data/train_v14_weighted.csv'); print(f'roberta: final training on {len(full)} (weighted)', flush=True)
model = train(full, weighted=True).cpu()
torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}, f'{OUT}/roberta_v14_full_fp16.pt')
print('done:', OUT)
