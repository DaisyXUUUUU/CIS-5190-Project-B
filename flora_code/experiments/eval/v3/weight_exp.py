"""Which slice of the v3 data helps? Model: v7 recipe (NB-LR + style). Same validation sets for every config.
Val sets are held out by headline from every training config.
  VAL-2025 : 6,000 random 2025 scraped headlines, 50/50
  VAL-LATE : 3,000 scraped headlines from the latest months, 50/50 (most "future-like")
"""
import sys, csv, random, numpy as np, scipy.sparse as sp
from collections import Counter
sys.path.insert(0, 'models/v7_nblr_style')
from model import binary_features, style_features
from preprocess import headline_text, label_of
from sklearn.linear_model import LogisticRegression

seen, data = set(), []
for r in csv.DictReader(open('data/train_full_v3.csv', newline='', encoding='utf-8')):
    h, lab = headline_text(r['url']), label_of(r['url'])
    if not lab or len(h.split()) < 3 or (h, lab) in seen: continue
    seen.add((h, lab)); data.append((h, int(lab == 'NBC'), r['origin'], (r['lastmod'] or '')[:7]))
print('usable headlines', len(data), Counter(d[2] for d in data))
months = Counter(d[3] for d in data if d[3])
print('latest months:', sorted(months.items())[-8:])

rng = random.Random(0)
def bal(pool, n):
    f = [d for d in pool if d[1] == 0]; b = [d for d in pool if d[1] == 1]; k = min(n // 2, len(f), len(b))
    return rng.sample(f, k) + rng.sample(b, k)
late_cut = sorted(months)[-3]                       # last 3 months present
VAL_LATE = bal([d for d in data if d[2] != 'provided' and d[3] >= late_cut], 3000)
taken = set(map(id, VAL_LATE))
VAL_2025 = bal([d for d in data if d[2] != 'provided' and d[3].startswith('2025') and id(d) not in taken], 6000)
held = set(d[0] for d in VAL_LATE + VAL_2025)
pool = [d for d in data if d[0] not in held]
print(f'VAL-2025 {len(VAL_2025)} | VAL-LATE {len(VAL_LATE)} (>= {late_cut}) | train pool {len(pool)}')

def yr(d): return int(d[3][:4]) if d[3] else 2025      # provided links are 2025 articles
def by_year(w): return lambda d: w.get(yr(d), w['old'])
CONFIGS = {
    'v3, 2024-2025 only':                   ([d for d in pool if yr(d) >= 2024], None),
    'w 2025:1 2024:1 2023:.1 old:.03':      (pool, by_year({2025: 1, 2024: 1, 2023: .1, 'old': .03})),
    'w 2025:1 2024:.5 2023:.1 old:.03':     (pool, by_year({2025: 1, 2024: .5, 2023: .1, 'old': .03})),
    'w 2025:1 2024:.5 2023:.2 old:.05':     (pool, by_year({2025: 1, 2024: .5, 2023: .2, 'old': .05})),
    'w 2025:1 2024:.3 2023:.1 old:0':       (pool, by_year({2025: 1, 2024: .3, 2023: .1, 'old': 0})),
    'w 2025:1 2024:.7 2023:0 old:0':        (pool, by_year({2025: 1, 2024: .7, 2023: 0, 'old': 0})),
}

def fit_eval(tr, wfn, C=0.05):
    w = np.ones(len(tr)) if wfn is None else np.array([wfn(d) for d in tr]); keep = w > 0; tr = [d for d, k in zip(tr, keep) if k]; w = w[keep]; w = w / w.mean()
    X = [d[0] for d in tr]; y = np.array([d[1] for d in tr])
    A = binary_features(X)
    p = np.asarray(A[y == 1].T @ w[y == 1]).ravel() + 1; q = np.asarray(A[y == 0].T @ w[y == 0]).ravel() + 1
    r = np.log((p / p.sum()) / (q / q.sum()))
    S = style_features(X); mu, sd = S.mean(0), S.std(0) + 1e-6
    Z = sp.hstack([A.multiply(r).tocsr(), sp.csr_matrix((S - mu) / sd)]).tocsr()
    m = LogisticRegression(C=C, max_iter=4000, class_weight='balanced').fit(Z, y, sample_weight=w)
    out = []
    for V in (VAL_2025, VAL_LATE):
        Xv = [d[0] for d in V]; Av = binary_features(Xv); Sv = style_features(Xv)
        Zv = sp.hstack([Av.multiply(r).tocsr(), sp.csr_matrix((Sv - mu) / sd)]).tocsr()
        out.append(np.mean(m.predict(Zv) == np.array([d[1] for d in V])))
    return out

print(f'{"config":34s} {"n_train":>8s} {"VAL-2025":>9s} {"VAL-LATE":>9s}')
for name, (tr, wfn) in CONFIGS.items():
    a, b = fit_eval(tr, wfn)
    print(f'{name:34s} {len(tr):8d} {a:9.4f} {b:9.4f}', flush=True)
