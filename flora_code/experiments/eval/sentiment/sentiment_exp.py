"""Exploratory: does headline sentiment (VADER) separate Fox from NBC? Data = v16 set (64,045 headlines);
test = the 942-link holdout (course links, never trained on)."""
import sys, numpy as np, pandas as pd, scipy.sparse as sp
from scipy.sparse import diags
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
d = pd.read_pickle('work/v16/v16_data.pkl')
an = SentimentIntensityAnalyzer()
V = pd.DataFrame([an.polarity_scores(t) for t in d.text]); d = pd.concat([d.reset_index(drop=True), V], axis=1)
d.to_pickle('sent.pkl')
d['src'] = np.where(d.y == 1, 'NBC', 'Fox')
d['cat'] = np.select([d.compound >= 0.05, d.compound <= -0.05], ['positive', 'negative'], 'neutral')
print('== 1. distribution (all 64,045 headlines) ==')
print(d.groupby('src').compound.agg(['mean', 'median', 'std']).round(3))
print((pd.crosstab(d.src, d.cat, normalize='index') * 100).round(1))
from scipy.stats import mannwhitneyu
fox, nbc = d[d.y == 0].compound, d[d.y == 1].compound
u = mannwhitneyu(fox, nbc); auc = u.statistic / (len(fox) * len(nbc))
print(f'Mann-Whitney p = {u.pvalue:.2e}; AUC of compound alone = {max(auc, 1 - auc):.3f} (0.5 = no signal)')
prov = d[d.origin == 'provided']
print('course links only:', prov.groupby('src').compound.mean().round(3).to_dict(), (pd.crosstab(prov.src, prov.cat, normalize='index') * 100).round(1).to_dict('index'))

print('\n== 2. sentiment-only classifiers (train: all but holdout, test: 942 holdout) ==')
F = ['neg', 'neu', 'pos', 'compound']; tr, ho = d.holdout == 0, d.holdout == 1; y = d.y.values
print(f'majority class: {max(y[ho].mean(), 1 - y[ho].mean()):.4f}')
lr = LogisticRegression(class_weight='balanced').fit(d.loc[tr, F], y[tr]); print(f'logistic regression: {(lr.predict(d.loc[ho, F]) == y[ho]).mean():.4f}')
rf = RandomForestClassifier(300, min_samples_leaf=20, n_jobs=-1, random_state=0, class_weight='balanced').fit(d.loc[tr, F], y[tr]); print(f'random forest: {(rf.predict(d.loc[ho, F]) == y[ho]).mean():.4f}')

print('\n== 3. does sentiment add anything to the text models? (942 holdout) ==')
sys.path.insert(0, 'work/v16/final'); from model import binary_features
X = binary_features(d.text.tolist()); w = d.w_a.values
p = 1 + X[tr.values][y[tr] == 1].T @ w[tr.values][y[tr] == 1]; q = 1 + X[tr.values][y[tr] == 0].T @ w[tr.values][y[tr] == 0]
r = np.log((p / p.sum()) / (q / q.sum()))
Z = (d[F].values - d.loc[tr, F].values.mean(0)) / d.loc[tr, F].values.std(0)
for name, M in [('NB-SVM', X @ diags(r)), ('NB-SVM + sentiment', sp.hstack([X @ diags(r), sp.csr_matrix(Z)]).tocsr())]:
    m = LogisticRegression(C=0.3, max_iter=5000).fit(M[tr.values], y[tr], sample_weight=w[tr.values])
    print(f'{name}: {(m.predict(M[ho.values]) == y[ho]).mean():.4f}')
yh = y[ho.values]; Ra = np.load('work/v16/scores/scheme_a_epoch3.npy'); nb = np.load('work/v16/nbsvm_w_a.npy')
cv = lambda S: np.mean([(cross_val_predict(LogisticRegression(), S, yh, cv=StratifiedKFold(5, shuffle=True, random_state=s)) == yh).mean() for s in range(20)])
print(f"RoBERTa + NB-SVM stacked: {cv(np.column_stack([Ra, nb])):.4f} | + sentiment: {cv(np.column_stack([Ra, nb, d.loc[ho, F].values])):.4f}")

print('\n== 4. most positive / negative words share by source ==')
for lab, sub in [('most negative', d.nsmallest(8, 'compound')), ('most positive', d.nlargest(8, 'compound'))]:
    print(lab, 'NBC share', round(sub.y.mean(), 2)); [print(f"   {s} {c:+.2f} {t}") for s, c, t in zip(sub.src, sub.compound, sub.text)]
for cat in ['negative', 'neutral', 'positive']:
    print(f"{cat}: {(d.cat == cat).mean() * 100:.1f}% of headlines, NBC share {d[d.cat == cat].y.mean():.3f}")
