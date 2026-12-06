"""Temporal holdout: the local yardstick for Project B.

Train on the original 4,800 links + scraped links dated before 2025; validate on scraped links dated
2025 or later, balanced 50/50 so "always Fox" scores 0.5. Inputs are headline words only (last path
segment, lower-cased, digit-containing words removed), matching the leaderboard input format.

On this split the official baseline scores 0.775 (leaderboard 0.755), so it tracks the leaderboard far
better than a random 80/20 split (0.92-0.99). Compare every new recipe here before submitting.

Run from the repo root:  python eval/temporal_holdout.py
"""
import csv, random, re
from urllib.parse import urlparse
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

def headline(u):
    segs = [s for s in urlparse(u).path.split('/') if s]
    tail = segs[-1] if segs else ''
    return ' '.join(w for w in re.split(r'[-_]+', tail.lower()) if w and not any(c.isdigit() for c in w))

rows = list(csv.DictReader(open('data/train_full.csv')))
data = []
seen = set()
for r in rows:
    h = headline(r['url']); y = int('nbcnews' in urlparse(r['url']).netloc)
    if len(h.split()) < 3 or (h, y) in seen: continue          # drop tiny/duplicate headlines
    seen.add((h, y)); data.append((h, y, r['origin'], r['lastmod'][:7]))
old = [d for d in data if d[2] == 'provided']
scr = [d for d in data if d[2] == 'scraped' and d[3]]
early = [d for d in scr if d[3] < '2025-01']
late  = [d for d in scr if d[3] >= '2025-01']
# balance the validation set so "always Fox" scores 0.5
rng = random.Random(0)
lf = [d for d in late if d[1] == 0]; ln = [d for d in late if d[1] == 1]; k = min(len(lf), len(ln))
val = rng.sample(lf, k) + rng.sample(ln, k)
train = old + early
print(f'train {len(train)} (NBC {np.mean([d[1] for d in train]):.2f}) | val (2025+, balanced) {len(val)}')
Xtr = [d[0] for d in train]; ytr = [d[1] for d in train]
Xva = [d[0] for d in val];   yva = [d[1] for d in val]

def run(name, vec, C):
    m = make_pipeline(vec, TfidfTransformer(sublinear_tf=True), LogisticRegression(C=C, max_iter=2000, class_weight='balanced'))
    m.fit(Xtr, ytr); acc = (m.predict(Xva) == np.array(yva)).mean()
    print(f'{name:38s} C={C:<5} val {acc:.4f}')
H = lambda **kw: HashingVectorizer(n_features=2**20, alternate_sign=False, norm=None, **kw)
for C in [0.3, 1, 3, 10]:
    run('word 1-gram', H(ngram_range=(1, 1)), C)
for C in [1, 3, 10]:
    run('word 1-2 gram', H(ngram_range=(1, 2)), C)
for C in [1, 3, 10]:
    run('char_wb 2-5 gram', H(analyzer='char_wb', ngram_range=(2, 5)), C)
for C in [1, 3, 10]:
    run('word 1-2 + char_wb 2-5', make_union(H(ngram_range=(1, 2)), H(analyzer='char_wb', ngram_range=(2, 5))), C)

# official baseline recipe on the same split
import importlib.util, sys, io, contextlib, torch
def imp(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
B = 'models/v0_baseline/'
bm = imp(B + 'model.py', 'model'); sys.modules['model'] = bm
sys.modules['preprocess'] = imp(B + 'preprocess.py', 'preprocess')
bt = imp(B + 'train_baseline.py', 'bt')
for ep in [5, 10]:
    bt.set_seed(42); m = bm.NewsClassifier()
    with contextlib.redirect_stdout(io.StringIO()):
        bt.train(m, Xtr, torch.tensor(ytr), Xva, torch.tensor(yva), epochs=ep)
    acc = (np.array(m.predict(Xva)) == np.array(yva)).mean()
    print(f'{"official baseline (EmbeddingBag MLP)":38s} ep={ep:<4} val {acc:.4f}')
