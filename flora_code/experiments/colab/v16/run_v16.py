"""v16 experiment on Colab: the V5 RoBERTa recipe, two data-weighting schemes, scored on the 942-link holdout.
usage: python run_v16.py a|b
  a = V5 weights: links before 2023 x0.3, everything else x1
  b = our v14 weights:    links before 2023 x0.1, course links x3, everything else x1
Everything else = train_roberta.py: roberta-base + standard classification head, max 48 tokens, batch 32,
AdamW lr 2e-5 (weight decay 0.01, not on bias/LayerNorm), 6% warmup + linear decay, 3 epochs, weighted CE.
Holdout = 20% of the course links (md5 rule from data_split.py); its headlines were also removed from the scraped rows.
Saves holdout scores after every epoch (no model weights: the final model is retrained on everything later).
"""
import math, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from transformers import AutoTokenizer, RobertaForSequenceClassification, get_linear_schedule_with_warmup

SCHEME = sys.argv[1]; WCOL = {'a': 'w_a', 'b': 'w_b'}[SCHEME]
EPOCHS, LR, BS, MAX_LEN, SEED = 3, 2e-5, 32, 48, 0
OUT = 'results_v16'; os.makedirs(OUT, exist_ok=True)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(SEED); rng = np.random.RandomState(SEED)

d = pd.read_csv('data/v16_data.csv', keep_default_na=False)
tr, ho = d[d.holdout == 0], d[d.holdout == 1]
texts, ys, ws = tr.text.tolist(), tr.y.values, tr[WCOL].values.astype(np.float32)
ho_texts, ho_y = ho.text.tolist(), ho.y.values
print(f'scheme {SCHEME} ({WCOL}); device {dev}; train {len(tr)}, holdout {len(ho)}; weights {pd.Series(ws).value_counts().to_dict()}', flush=True)

tok = AutoTokenizer.from_pretrained('roberta-base')
model = RobertaForSequenceClassification.from_pretrained('roberta-base', num_labels=2).to(dev)
no_decay = ('bias', 'LayerNorm.weight')
opt = torch.optim.AdamW([
    {'params': [p for n, p in model.named_parameters() if not n.endswith(no_decay)], 'weight_decay': 0.01},
    {'params': [p for n, p in model.named_parameters() if n.endswith(no_decay)], 'weight_decay': 0.0}], lr=LR)
steps = EPOCHS * math.ceil(len(texts) / BS)
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')

@torch.no_grad()
def scores(tx):
    model.eval(); out = []
    for i in range(0, len(tx), 256):
        enc = tok(tx[i:i + 256], truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt').to(dev)
        lg = model(**enc).logits.float(); out.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
    return np.concatenate(out)

for ep in range(1, EPOCHS + 1):
    model.train(); order = rng.permutation(len(texts)); t0 = time.time(); run = 0.0
    for i in range(0, len(order), BS):
        idx = order[i:i + BS]
        enc = tok([texts[j] for j in idx], truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt').to(dev)
        y = torch.tensor(ys[idx], device=dev); w = torch.tensor(ws[idx], device=dev)
        with torch.autocast('cuda', dtype=torch.float16, enabled=dev.type == 'cuda'):
            lg = model(**enc).logits
        loss = (F.cross_entropy(lg.float(), y, reduction='none') * w).sum() / w.sum()
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
        run += loss.item() * len(idx)
    s = scores(ho_texts); np.save(f'{OUT}/scheme_{SCHEME}_epoch{ep}.npy', s)
    print(f'epoch {ep}: loss {run / len(texts):.4f} | holdout acc {((s > 0) == ho_y).mean():.4f} ({time.time() - t0:.0f}s)', flush=True)
print('done')
