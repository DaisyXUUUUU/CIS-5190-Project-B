# Run from the repo root, e.g. python eval/experiments/round2_nblr_ensemble_curve.py
# round3 needs GloVe: download glove-wiki-gigaword-100.gz from github.com/RaRe-Technologies/gensim-data releases to data/glove100.gz
import sys, gzip, numpy as np, scipy.sparse as sp
sys.path.insert(0, 'models/v5_tfidf_word_char')
from train import load, temporal_split
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

data = load('data/train_full.csv')
tr, va = temporal_split(data)
Xt = [d[0] for d in tr]; yt = np.array([d[1] for d in tr]); Xv = [d[0] for d in va]; yv = np.array([d[1] for d in va])
need = set(w for t in Xt + Xv for w in t.split())
E = {}
with gzip.open('data/glove100.gz', 'rt') as f:
    next(f)
    for line in f:
        w, rest = line.split(' ', 1)
        if w in need: E[w] = np.array(rest.split(), dtype=np.float32)
cov = lambda X: np.mean([w in E for t in X for w in t.split()])
print(f'GloVe word coverage: train {cov(Xt):.3f}  val {cov(Xv):.3f}')
def emb(X):
    out = np.zeros((len(X), 100), np.float32)
    for i, t in enumerate(X):
        v = [E[w] for w in t.split() if w in E]
        if v: out[i] = np.mean(v, 0)
    return out
Gt, Gv = emb(Xt), emb(Xv)
sc = StandardScaler().fit(Gt); Gt, Gv = sc.transform(Gt), sc.transform(Gv)
acc = lambda p: np.mean((p > 0.5) == yv)

pg = LogisticRegression(C=1, max_iter=3000, class_weight='balanced').fit(Gt, yt).predict_proba(Gv)[:, 1]
print(f'GloVe mean -> LR                 {acc(pg):.4f}')

from sklearn.neural_network import MLPClassifier
pm = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, early_stopping=True, random_state=0, max_iter=200).fit(Gt, yt).predict_proba(Gv)[:, 1]
print(f'GloVe mean -> MLP                {acc(pm):.4f}')

def H(**kw): return HashingVectorizer(n_features=2**20, alternate_sign=False, norm=None, **kw)
w, c = H(ngram_range=(1, 2)), H(analyzer='char_wb', ngram_range=(2, 5))
At = sp.hstack([w.transform(Xt), c.transform(Xt)]).tocsr(); Av = sp.hstack([w.transform(Xv), c.transform(Xv)]).tocsr()
Ab, Avb = (At > 0).astype(np.float64), (Av > 0).astype(np.float64)
p = np.asarray(Ab[yt == 1].sum(0)).ravel() + 1; q = np.asarray(Ab[yt == 0].sum(0)).ravel() + 1
r = np.log((p / p.sum()) / (q / q.sum()))
Bt, Bv = Ab.multiply(r).tocsr(), Avb.multiply(r).tocsr()
pn = LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced').fit(Bt, yt).predict_proba(Bv)[:, 1]
print(f'NB-LR                            {acc(pn):.4f}')
for wgt in [0.1, 0.2, 0.3, 0.5]:
    St = sp.hstack([Bt, sp.csr_matrix(Gt * wgt)]).tocsr(); Sv = sp.hstack([Bv, sp.csr_matrix(Gv * wgt)]).tocsr()
    pc = LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced').fit(St, yt).predict_proba(Sv)[:, 1]
    print(f'NB-LR + GloVe features (w={wgt})   {acc(pc):.4f}')
for a in [0.2, 0.3, 0.4]:
    print(f'avg NB-LR & GloVe-MLP (a={a})    {acc((1-a)*pn + a*pm):.4f}')
