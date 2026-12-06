"""v17: the untested borrowings between our recipe and the V5 recipe, each scored on the 942-link holdout.
usage: python run_v17.py E0|E1|E2|R1|L1|L2

  run  model    head  recipe  data weights   what it tests
  E0   ELECTRA  mean  ours    b (ours)       baseline: our ELECTRA as in v14
  E1   ELECTRA  cls   ours    b              V5's classification head on our model
  E2   ELECTRA  mean  V5      b              V5's training settings on our model
  R1   RoBERTa  mean  V5      a (V5)         our mean-pooling head on the V5 model (compare with v16 run 'a': 0.889)
  L1   ELECTRA-large  mean  ours, lr 2e-5  b    model size: compare with E0 (0.899)
  L2   ELECTRA-large  mean  ours, lr 5e-5  b    same, E0's exact lr (large models sometimes diverge at this lr)

  head mean = average of all token vectors -> linear            (ours)
  head cls  = first token -> dense -> tanh -> linear            (V5, Hugging Face RobertaClassificationHead)
  recipe ours = lr 5e-5 (head 1e-3), 2 epochs, no dropout, class-balanced loss, weight decay on everything
  recipe v5   = lr 2e-5 everywhere, 3 epochs, dropout 0.1, no class balancing, no weight decay on bias/LayerNorm
  weights a = pre-2023 x0.3 · b = pre-2023 x0.1, course links x3
Common: batch 32, max 48 tokens, AdamW, 6% warmup + linear decay, grad clip 1.0, weighted CE, fp16 autocast, seed 0.
Holdout = 20% of the course links (md5 rule); its 34 duplicate headlines were removed from training.
"""
import math, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

RUNS = {'E0': ('google/electra-base-discriminator', 'mean', 'ours', 'w_b'),
        'E1': ('google/electra-base-discriminator', 'cls', 'ours', 'w_b'),
        'E2': ('google/electra-base-discriminator', 'mean', 'v5', 'w_b'),
        'R1': ('roberta-base', 'mean', 'v5', 'w_a'),
        'L1': ('google/electra-large-discriminator', 'mean', 'ours', 'w_b'),     # = E0 with the large model, lr 2e-5
        'L2': ('google/electra-large-discriminator', 'mean', 'ours', 'w_b')}     # = E0 with the large model, lr 5e-5
RUN = sys.argv[1]; BASE, HEAD, RECIPE, WCOL = RUNS[RUN]
LOCAL = len(sys.argv) > 2                                   # smoke test: random weights from a local config
LR, HEAD_LR, EPOCHS, DROPOUT = (5e-5, 1e-3, 2, 0.0) if RECIPE == 'ours' else (2e-5, 2e-5, 3, 0.1)
if RUN == 'L1':
    LR = 2e-5                      # large models are usually fine-tuned with a lower lr (5e-5 can diverge)
BS, MAX_LEN, SEED = 32, 48, 0
OUT = 'results_v17'; os.makedirs(OUT, exist_ok=True)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(SEED); rng = np.random.RandomState(SEED)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        src = sys.argv[2] if LOCAL else BASE
        cfg = AutoConfig.from_pretrained(src, hidden_dropout_prob=DROPOUT, attention_probs_dropout_prob=DROPOUT)
        self.enc = AutoModel.from_config(cfg) if LOCAL else AutoModel.from_pretrained(BASE, config=cfg)
        h = cfg.hidden_size; self.drop = nn.Dropout(DROPOUT)
        if HEAD == 'cls':
            self.dense = nn.Linear(h, h)
        self.out = nn.Linear(h, 2)

    def forward(self, ids, mask):
        x = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        if HEAD == 'mean':
            m = mask.unsqueeze(-1).to(x.dtype); z = (x * m).sum(1) / m.sum(1).clamp(min=1.0)
        else:
            z = torch.tanh(self.dense(self.drop(x[:, 0])))
        return self.out(self.drop(z))

d = pd.read_csv('data/v16_data.csv', keep_default_na=False)
tr, ho = d[d.holdout == 0], d[d.holdout == 1]
texts, ys, ws = tr.text.tolist(), tr.y.values, tr[WCOL].values.astype(np.float32)
ho_texts, ho_y = ho.text.tolist(), ho.y.values
print(f'{RUN}: {BASE} | head {HEAD} | recipe {RECIPE} (lr {LR}, head lr {HEAD_LR}, {EPOCHS} epochs, dropout {DROPOUT}) | weights {WCOL} | train {len(tr)}, holdout {len(ho)}', flush=True)
tok = AutoTokenizer.from_pretrained(sys.argv[2] if LOCAL else BASE)
model = Net().to(dev)
named = list(model.named_parameters())
is_head = lambda n: not n.startswith('enc.')
if RECIPE == 'ours':
    groups = [{'params': [p for n, p in named if not is_head(n)], 'lr': LR, 'weight_decay': 0.01},
              {'params': [p for n, p in named if is_head(n)], 'lr': HEAD_LR, 'weight_decay': 0.01}]
else:
    nd = lambda n: n.endswith('bias') or 'LayerNorm' in n
    groups = [{'params': [p for n, p in named if not nd(n)], 'lr': LR, 'weight_decay': 0.01},
              {'params': [p for n, p in named if nd(n)], 'lr': LR, 'weight_decay': 0.0}]
opt = torch.optim.AdamW(groups)
steps = EPOCHS * math.ceil(len(texts) / BS)
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')
cw = torch.tensor([len(ys) / (2 * (ys == 0).sum()), len(ys) / (2 * (ys == 1).sum())], dtype=torch.float32, device=dev) if RECIPE == 'ours' else None

def batch(tx):
    enc = tok(tx, truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt')
    return enc['input_ids'].to(dev), enc['attention_mask'].to(dev)

@torch.no_grad()
def scores(tx):
    model.eval(); out = []
    for i in range(0, len(tx), 256):
        with torch.autocast('cuda', dtype=torch.float16, enabled=dev.type == 'cuda'):
            lg = model(*batch(tx[i:i + 256])).float()
        out.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
    return np.concatenate(out)

for ep in range(1, EPOCHS + 1):
    model.train(); order = rng.permutation(len(texts)); t0 = time.time(); run = 0.0
    for i in range(0, len(order), BS):
        idx = order[i:i + BS]
        y = torch.tensor(ys[idx], device=dev); w = torch.tensor(ws[idx], device=dev)
        with torch.autocast('cuda', dtype=torch.float16, enabled=dev.type == 'cuda'):
            lg = model(*batch([texts[j] for j in idx]))
        loss = (F.cross_entropy(lg.float(), y, weight=cw, reduction='none') * w).sum() / w.sum()
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
        run += loss.item() * len(idx)
    s = scores(ho_texts); np.save(f'{OUT}/{RUN}_epoch{ep}.npy', s)
    print(f'  epoch {ep}: loss {run / len(texts):.4f} | holdout acc {((s > 0) == ho_y).mean():.4f} ({time.time() - t0:.0f}s)', flush=True)
if RUN.startswith('L'):              # keep the weights: trained without the holdout, so usable as-is later
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in model.cpu().state_dict().items()}, f'{OUT}/{RUN}_fp16.pt')
    print('saved', f'{OUT}/{RUN}_fp16.pt')
print('done', RUN)
