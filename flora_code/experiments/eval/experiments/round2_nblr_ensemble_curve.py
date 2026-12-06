# Run from the repo root, e.g. python eval/experiments/round2_nblr_ensemble_curve.py
# round3 needs GloVe: download glove-wiki-gigaword-100.gz from github.com/RaRe-Technologies/gensim-data releases to data/glove100.gz
import sys, io, contextlib, importlib.util, random, numpy as np, scipy.sparse as sp, torch
sys.path.insert(0, 'models/v5_tfidf_word_char')
from train import load, temporal_split
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression

data = load('data/train_full.csv')
tr, va = temporal_split(data)
Xt = [d[0] for d in tr]; yt = np.array([d[1] for d in tr]); Xv = [d[0] for d in va]; yv = np.array([d[1] for d in va])
def H(**kw): return HashingVectorizer(n_features=2**20, alternate_sign=False, norm=None, **kw)
w, c = H(ngram_range=(1, 2)), H(analyzer='char_wb', ngram_range=(2, 5))
At = sp.hstack([w.transform(Xt), c.transform(Xt)]).tocsr(); Av = sp.hstack([w.transform(Xv), c.transform(Xv)]).tocsr()
acc = lambda p: np.mean((p > 0.5) == yv)

# v5 LR
tf = TfidfTransformer(sublinear_tf=True).fit(At)
lr = LogisticRegression(C=10, max_iter=3000, class_weight='balanced').fit(tf.transform(At), yt)
p_lr = lr.predict_proba(tf.transform(Av))[:, 1]; print(f'LR (v5)                 {acc(p_lr):.4f}')

# NB-LR
def nb_feats(A, y, rows=None):
    Ab = (A > 0).astype(np.float64)
    p = np.asarray(Ab[y == 1].sum(0)).ravel() + 1; q = np.asarray(Ab[y == 0].sum(0)).ravel() + 1
    return np.log((p / p.sum()) / (q / q.sum()))
r = nb_feats(At, yt)
Bt = (At > 0).astype(np.float64).multiply(r).tocsr(); Bv = (Av > 0).astype(np.float64).multiply(r).tocsr()
best = None
for C in [0.02, 0.05, 0.1, 0.15]:
    m = LogisticRegression(C=C, max_iter=3000, class_weight='balanced').fit(Bt, yt)
    pr = m.predict_proba(Bv)[:, 1]; print(f'NB-LR C={C:<5}           {acc(pr):.4f}')
    if C == 0.1: p_nb = pr

# baseline MLP
def imp(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
B = 'models/v0_baseline/'
bm = imp(B + 'model.py', 'model'); sys.modules['model'] = bm; sys.modules['preprocess'] = imp(B + 'preprocess.py', 'preprocess')
bt = imp(B + 'train_baseline.py', 'bt'); bt.set_seed(42); mlp = bm.NewsClassifier()
with contextlib.redirect_stdout(io.StringIO()):
    bt.train(mlp, Xt, torch.tensor(yt), Xv, torch.tensor(yv), epochs=5)
ids, off = bt.texts_to_bag_inputs(Xv, mlp.num_buckets)
with torch.no_grad(): p_mlp = torch.softmax(mlp(ids, off), -1)[:, 1].numpy()
print(f'baseline MLP            {acc(p_mlp):.4f}')

# ensembles (probability average)
for name, ps in [('LR + NB-LR', [p_lr, p_nb]), ('LR + MLP', [p_lr, p_mlp]), ('NB-LR + MLP', [p_nb, p_mlp]), ('LR + NB-LR + MLP', [p_lr, p_nb, p_mlp])]:
    print(f'ensemble {name:16s} {acc(np.mean(ps, 0)):.4f}')

# learning curve for v5 LR: does more data still help?
print('learning curve (v5 LR):')
rng = random.Random(0); idx = list(range(len(Xt))); rng.shuffle(idx)
for frac in [0.25, 0.5, 0.75, 1.0]:
    sel = idx[: int(len(idx) * frac)]
    A = At[sel]; t2 = TfidfTransformer(sublinear_tf=True).fit(A)
    m = LogisticRegression(C=10, max_iter=3000, class_weight='balanced').fit(t2.transform(A), yt[sel])
    print(f'  {len(sel):6d} train headlines -> {acc(m.predict_proba(t2.transform(Av))[:, 1]):.4f}')
