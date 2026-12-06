# Run from the repo root, e.g. python eval/experiments/round2_nblr_ensemble_curve.py
# round3 needs GloVe: download glove-wiki-gigaword-100.gz from github.com/RaRe-Technologies/gensim-data releases to data/glove100.gz
import sys, time, numpy as np, scipy.sparse as sp
sys.path.insert(0, 'models/v5_tfidf_word_char')
from train import load, temporal_split
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB

data = load('data/train_full.csv')
tr, va = temporal_split(data)
Xt = [d[0] for d in tr]; yt = np.array([d[1] for d in tr])
Xv = [d[0] for d in va]; yv = np.array([d[1] for d in va])
print(f'train {len(tr)}  val {len(va)}')

def H(**kw): return HashingVectorizer(n_features=2**20, alternate_sign=False, norm=None, **kw)
cache = {}
def feats(spec):
    if spec in cache: return cache[spec]
    parts = []
    for p in spec.split('+'):
        kind, lo, hi = p.split(':')
        v = H(ngram_range=(int(lo), int(hi))) if kind == 'w' else H(analyzer=kind, ngram_range=(int(lo), int(hi)))
        parts.append((v.transform(Xt), v.transform(Xv)))
    A = sp.hstack([a for a, _ in parts]).tocsr(); B = sp.hstack([b for _, b in parts]).tocsr()
    cache[spec] = (A, B); return A, B

def tfidf(A, B, sub=True):
    t = TfidfTransformer(sublinear_tf=sub).fit(A); return t.transform(A), t.transform(B)

def report(name, pred):
    print(f'{name:55s} {np.mean(pred == yv):.4f}', flush=True)

# 1) LR: feature sets x C
for spec in ['w:1:2+char_wb:2:5', 'w:1:2+char_wb:1:6', 'w:1:3+char_wb:2:5', 'w:1:2+char:2:5', 'w:1:2+char_wb:3:6']:
    A, B = tfidf(*feats(spec))
    for C in [5, 10, 20, 40]:
        m = LogisticRegression(C=C, max_iter=3000, class_weight='balanced').fit(A, yt)
        report(f'LR  {spec:25s} C={C}', m.predict(B))

# 2) linear SVM
A, B = tfidf(*feats('w:1:2+char_wb:2:5'))
for C in [0.1, 0.3, 1]:
    report(f'SVM w:1:2+char_wb:2:5 C={C}', LinearSVC(C=C, class_weight='balanced').fit(A, yt).predict(B))

# 3) NB-SVM (log-count-ratio features + LR), strong for short text
Araw, Braw = feats('w:1:2+char_wb:2:5')
Ab = (Araw > 0).astype(np.float64); Bb = (Braw > 0).astype(np.float64)
p = np.asarray(Ab[yt == 1].sum(0)).ravel() + 1; q = np.asarray(Ab[yt == 0].sum(0)).ravel() + 1
r = np.log((p / p.sum()) / (q / q.sum()))
An = Ab.multiply(r).tocsr(); Bn = Bb.multiply(r).tocsr()
for C in [0.1, 0.3, 1, 3]:
    report(f'NB-LR w:1:2+char_wb:2:5 C={C}', LogisticRegression(C=C, max_iter=3000, class_weight='balanced').fit(An, yt).predict(Bn))

# 4) Complement NB
for a in [0.1, 0.3, 1]:
    report(f'ComplementNB w:1:2+char_wb:2:5 alpha={a}', ComplementNB(alpha=a).fit(Araw, yt).predict(Braw))
