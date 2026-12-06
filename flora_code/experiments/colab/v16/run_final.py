"""v16 final on Colab: the V5 RoBERTa recipe (weights a: pre-2023 x0.3, 3 epochs, lr 2e-5, standard head) trained on
ALL 64,045 rows, i.e. including the 942-link holdout. Saves the fine-tuned weights in fp16 (~250 MB)."""
import math, os, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from transformers import AutoTokenizer, RobertaForSequenceClassification, get_linear_schedule_with_warmup

EPOCHS, LR, BS, MAX_LEN, SEED = 3, 2e-5, 32, 48, 0
os.makedirs('results_final', exist_ok=True)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(SEED); rng = np.random.RandomState(SEED)
d = pd.read_csv('data/v16_data.csv', keep_default_na=False)
texts, ys, ws = d.text.tolist(), d.y.values, d.w_a.values.astype(np.float32)
print(f'device {dev}; train {len(d)} (holdout included); weights {pd.Series(ws).value_counts().to_dict()}', flush=True)
tok = AutoTokenizer.from_pretrained('roberta-base')
model = RobertaForSequenceClassification.from_pretrained('roberta-base', num_labels=2).to(dev)
no_decay = ('bias', 'LayerNorm.weight')
opt = torch.optim.AdamW([
    {'params': [p for n, p in model.named_parameters() if not n.endswith(no_decay)], 'weight_decay': 0.01},
    {'params': [p for n, p in model.named_parameters() if n.endswith(no_decay)], 'weight_decay': 0.0}], lr=LR)
steps = EPOCHS * math.ceil(len(texts) / BS)
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')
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
    print(f'epoch {ep}: loss {run / len(texts):.4f} ({time.time() - t0:.0f}s)', flush=True)
sd = {k: (v.half() if v.is_floating_point() else v) for k, v in model.cpu().state_dict().items()}
torch.save(sd, 'results_final/roberta_final_fp16.pt'); print('saved results_final/roberta_final_fp16.pt')
