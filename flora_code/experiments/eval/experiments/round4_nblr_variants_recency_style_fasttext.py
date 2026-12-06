# Run from the repo root.
import sys, numpy as np, scipy.sparse as sp, torch, torch.nn as nn, random
sys.path.insert(0, 'models/v6_nblr')
from train import load, temporal_split
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression

data = load('data/train_full.csv'); tr, va = temporal_split(data)
Xt = [d[0] for d in tr]; yt = np.array([d[1] for d in tr]); Xv = [d[0] for d in va]; yv = np.array([d[1] for d in va])
mt = [d[3] for d in tr]
acc = lambda s: np.mean((s > 0) == yv)
def H(kind, lo, hi, n=2**20):
    return HashingVectorizer(n_features=n, ngram_range=(lo, hi), alternate_sign=False, norm=None, binary=True, **({} if kind == 'w' else {'analyzer': kind}))
def build(spec):
    vs = [H(*p) for p in spec]
    return (sp.hstack([v.transform(Xt) for v in vs]).tocsr().astype(np.float64), sp.hstack([v.transform(Xv) for v in vs]).tocsr().astype(np.float64))
def nblr(A, B, C=0.05, alpha=1.0, sw=None, extra=None):
    p = np.asarray(A[yt == 1].sum(0)).ravel() + alpha; q = np.asarray(A[yt == 0].sum(0)).ravel() + alpha
    r = np.log((p / p.sum()) / (q / q.sum()))
    At, Bv = A.multiply(r).tocsr(), B.multiply(r).tocsr()
    if extra is not None: At = sp.hstack([At, sp.csr_matrix(extra[0])]).tocsr(); Bv = sp.hstack([Bv, sp.csr_matrix(extra[1])]).tocsr()
    m = LogisticRegression(C=C, max_iter=4000, class_weight='balanced').fit(At, yt, sample_weight=sw)
    return m.decision_function(Bv)

base_spec = [('w', 1, 2), ('char_wb', 2, 5)]
A, B = build(base_spec); s_v6 = nblr(A, B); print(f'v6 NB-LR                         {acc(s_v6):.4f}', flush=True)

print('-- NB-LR feature / smoothing variants')
for name, spec in [('w1-3 + cwb2-5', [('w', 1, 3), ('char_wb', 2, 5)]), ('w1-2 + cwb1-6', [('w', 1, 2), ('char_wb', 1, 6)]),
                   ('w1-2 + char2-6', [('w', 1, 2), ('char', 2, 6)]), ('w1-2 + cwb2-5 + char4-7', [('w', 1, 2), ('char_wb', 2, 5), ('char', 4, 7)])]:
    a, b = build(spec)
    for C in [0.03, 0.05, 0.1]: print(f'{name:28s} C={C:<5} {acc(nblr(a, b, C)):.4f}', flush=True)
for al in [0.25, 0.5, 2.0]: print(f'alpha={al:<5}                       {acc(nblr(A, B, alpha=al)):.4f}', flush=True)

print('-- recency weighting (provided rows have no date: treat as recent)')
def wts(h):
    out = []
    for m in mt:
        if not m: out.append(1.0); continue
        yr, mo = int(m[:4]), int(m[5:7]); age = (2025 - yr) * 12 + (1 - mo)
        out.append(0.5 ** (max(age, 0) / h))
    w = np.array(out); return w / w.mean()
for h in [6, 12, 24]: print(f'half-life {h:2d} months              {acc(nblr(A, B, sw=wts(h))):.4f}', flush=True)

print('-- style features appended')
STOP = set('a an the of in on at to for from by with as is are was were be been it its this that and or but not after before over into about s t'.split())
def style(X):
    f = []
    for t in X:
        w = t.split(); n = len(w)
        f.append([n / 10, sum(x in STOP for x in w) / max(n, 1), np.mean([len(x) for x in w]) / 6 if w else 0, float('s' in w), float(any(x in ('live', 'updates') for x in w))])
    return np.array(f)
St, Sv = style(Xt), style(Xv); mu, sd = St.mean(0), St.std(0) + 1e-6
for k in [0.5, 1, 2]: print(f'style x{k:<4}                      {acc(nblr(A, B, extra=((St-mu)/sd*k, (Sv-mu)/sd*k))):.4f}', flush=True)

print('-- fastText-style neural model (hashed word 1-2 + char 3-5 bag -> 64d -> linear)')
def ids(X, n=2**20):
    hv = [H('w', 1, 2, n), H('char_wb', 3, 5, n)]
    M = sp.hstack([v.transform(X) for v in hv]).tocsr(); return M
Mt, Mv = ids(Xt), ids(Xv)
def bag(M, rows):
    sub = M[rows]; return torch.tensor(sub.indices, dtype=torch.long), torch.tensor(sub.indptr[:-1], dtype=torch.long)
torch.manual_seed(0); random.seed(0)
emb = nn.EmbeddingBag(2 * 2**20, 64, mode='mean'); head = nn.Linear(64, 2)
opt = torch.optim.Adam(list(emb.parameters()) + list(head.parameters()), lr=3e-3)
best, s_ft = 0, None
for ep in range(8):
    idx = np.random.RandomState(ep).permutation(len(Xt))
    for i in range(0, len(idx), 256):
        r = idx[i:i+256]; t, o = bag(Mt, r); opt.zero_grad()
        nn.functional.cross_entropy(head(emb(t, o)), torch.tensor(yt[r])).backward(); opt.step()
    with torch.no_grad():
        t, o = bag(Mv, np.arange(len(Xv))); lg = head(emb(t, o)); s = (lg[:, 1] - lg[:, 0]).numpy()
    print(f'  epoch {ep+1}: {acc(s):.4f}', flush=True)
    if ep == 3: s_ft = s
z = lambda s: s / np.std(s)
for a in [0.2, 0.3, 0.5]: print(f'ensemble v6 + fastText(ep4) a={a}   {acc((1-a)*z(s_v6) + a*z(s_ft)):.4f}')
