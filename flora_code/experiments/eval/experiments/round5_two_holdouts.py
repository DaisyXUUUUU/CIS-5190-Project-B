# Run from the repo root.
"""Combine the winners (char 2-6, style features) and confirm on TWO temporal holdouts."""
import sys, random, numpy as np, scipy.sparse as sp
sys.path.insert(0, 'models/v6_nblr')
from train import load
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression

data = load('data/train_full.csv')
def split(cut_lo, cut_hi, seed=0):
    train = [d for d in data if d[2] == 'provided' or (d[2] == 'scraped' and d[3] and d[3] < cut_lo)]
    late = [d for d in data if d[2] == 'scraped' and cut_lo <= d[3] < cut_hi]
    rng = random.Random(seed); f = [d for d in late if d[1] == 0]; n = [d for d in late if d[1] == 1]; k = min(len(f), len(n))
    return train, rng.sample(f, k) + rng.sample(n, k)
SPLITS = {'A: val 2025+': split('2025-01', '9999'), 'B: val 2024H2': split('2024-07', '2025-01')}

STOP = set('a an the of in on at to for from by with as is are was were be been it its this that and or but not after before over into about s t'.split())
def style(X):
    out = []
    for t in X:
        w = t.split(); n = len(w)
        out.append([n / 10, sum(x in STOP for x in w) / max(n, 1), np.mean([len(x) for x in w]) / 6 if w else 0, float('s' in w), float(any(x in ('live', 'updates') for x in w))])
    return np.array(out)
def H(kind, lo, hi):
    return HashingVectorizer(n_features=2**20, ngram_range=(lo, hi), alternate_sign=False, norm=None, binary=True, **({} if kind == 'w' else {'analyzer': kind}))

def run(tr, va, spec, C, use_style):
    Xt = [d[0] for d in tr]; yt = np.array([d[1] for d in tr]); Xv = [d[0] for d in va]; yv = np.array([d[1] for d in va])
    vs = [H(*p) for p in spec]
    A = sp.hstack([v.transform(Xt) for v in vs]).tocsr().astype(np.float64); B = sp.hstack([v.transform(Xv) for v in vs]).tocsr().astype(np.float64)
    p = np.asarray(A[yt == 1].sum(0)).ravel() + 1; q = np.asarray(A[yt == 0].sum(0)).ravel() + 1
    r = np.log((p / p.sum()) / (q / q.sum())); A, B = A.multiply(r).tocsr(), B.multiply(r).tocsr()
    if use_style:
        St, Sv = style(Xt), style(Xv); mu, sd = St.mean(0), St.std(0) + 1e-6
        A = sp.hstack([A, sp.csr_matrix((St - mu) / sd)]).tocsr(); B = sp.hstack([B, sp.csr_matrix((Sv - mu) / sd)]).tocsr()
    m = LogisticRegression(C=C, max_iter=4000, class_weight='balanced').fit(A, yt)
    return np.mean(m.predict(B) == yv)

configs = [('v6: w1-2 + cwb2-5', [('w', 1, 2), ('char_wb', 2, 5)], 0.05, False),
           ('v6 + style', [('w', 1, 2), ('char_wb', 2, 5)], 0.05, True),
           ('w1-2 + char2-6', [('w', 1, 2), ('char', 2, 6)], 0.03, False),
           ('w1-2 + char2-6 + style', [('w', 1, 2), ('char', 2, 6)], 0.03, True),
           ('w1-2 + char2-6 + style C=.05', [('w', 1, 2), ('char', 2, 6)], 0.05, True),
           ('w1-3 + char2-6 + style', [('w', 1, 3), ('char', 2, 6)], 0.03, True)]
print(f'{"config":32s} ' + '  '.join(f'{k:>14s}' for k in SPLITS) + '   mean')
for name, spec, C, st in configs:
    r = [run(*SPLITS[k], spec, C, st) for k in SPLITS]
    print(f'{name:32s} ' + '  '.join(f'{x:14.4f}' for x in r) + f'   {np.mean(r):.4f}', flush=True)
print('split sizes:', {k: (len(v[0]), len(v[1])) for k, v in SPLITS.items()})
