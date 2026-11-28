"""Draws report/figures/drift_fig.pdf (two-panel figure for the drift section). Run in data/drift/."""
import html, os, re
from urllib.parse import unquote, urlparse
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("drift_dataset.csv"); df["headline"] = df["headline"].fillna("")
YEARS = sorted(df.year.unique()); SEEDS = [0, 1, 2]; T = YEARS[-1]
def model(): return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LogisticRegression(C=4.0, max_iter=2000)
def fit(train, w=None):
    v, c = model(); c.fit(v.fit_transform(train.headline), train.label, sample_weight=w); return v, c
def acc(vc, test): v, c = vc; return (c.predict(v.transform(test.headline)) == test.label).mean()
def bal(vc, test):
    v, c = vc; p = c.predict(v.transform(test.headline)); y = test.label.values
    return np.mean([(p[y == k] == k).mean() for k in (0, 1)])
SPL = []
for s in SEEDS:
    tr, te = {}, {}
    for y, g in df.groupby("year"):
        a, b = train_test_split(g, test_size=0.2, stratify=g.label, random_state=s); tr[y], te[y] = a, b
    SPL.append((tr, te))

def s2t(u):
    segs = [x for x in urlparse(u).path.split("/") if x]; t = segs[-1] if segs else ""
    t = t.rsplit(".", 1)[0] if t.endswith((".html", ".htm")) else t
    t = unquote(html.unescape(t)).lower()
    return " ".join(w for w in re.split(r"[-_\s]+", t) if w and not any(ch.isdigit() for ch in w))
ut = pd.read_csv("../../url_train.csv"); ut["headline"] = ut.url.map(s2t); ut["label"] = ut.url.str.contains("nbcnews.com").astype(int)
ut["source"] = np.where(ut.label == 1, "nbc", "fox")
ut["section"] = ut.url.map(lambda u: (lambda s: s[0] if len(s) > 1 else "")([x for x in urlparse(u).path.split("/") if x]))
share = df.assign(section=df.section.fillna("")).groupby("source").section.value_counts(normalize=True)
keep = {k for k, v in share.items() if v >= 0.005}
utm = ut[[(s, c) in keep for s, c in zip(ut.source, ut.section)]]
clean = lambda d: d[~d.url.isin(set(ut.url)) & ~d.headline.isin(set(ut.headline))]

a_own, a_ext = [], []
for y in YEARS:
    a_own.append(np.mean([acc(fit(tr[y]), te[T]) for tr, te in SPL]))
    a_ext.append(np.mean([bal(fit(clean(tr[y])), utm) for tr, _ in SPL]))
old_new = {k: np.mean([acc(fit(pd.concat([tr[y] for y in ys])), te[T]) for tr, te in SPL])
           for k, ys in {"2018-20": [2018, 2019, 2020], "2022-24": [2022, 2023, 2024]}.items()}

NS, WS = [300, 1000, 2400], [0, 0.1, 0.3, 0.5, 1.0]
W = {}
for n in NS:
    for w in WS + ["decay"]:
        r = []
        for s, (tr, te) in zip(SEEDS, SPL):
            old = pd.concat([tr[y] for y in YEARS if y != T]); new = tr[T].sample(n=n, random_state=s)
            if w == 0: r.append(acc(fit(new), te[T])); continue
            ow = 0.7 ** (T - old.year.values) if w == "decay" else np.full(len(old), w)
            r.append(acc(fit(pd.concat([new, old]), np.concatenate([np.ones(len(new)), ow])), te[T]))
        W[(n, w)] = np.mean(r)
print("own", np.round(a_own, 3)); print("ext", np.round(a_ext, 3)); print(old_new)
print({k: round(v, 3) for k, v in W.items()})

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 7, "font.family": "serif"})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.35))
ax1.plot(YEARS, a_own, "o-", color="#1f4e79", ms=3.5, label="our 2025 test split (acc.)")
ax1.plot(YEARS, a_ext, "s--", color="#c0504d", ms=3.5, label="provided url_train (bal. acc.)")
ax1.axhline(0.5, color="grey", lw=0.8, ls=":"); ax1.text(2018, 0.505, "chance", color="grey", fontsize=6.5)
ax1.set_xlabel("training year (2,400 links each)"); ax1.set_ylabel("accuracy on 2025 links")
ax1.set_title("(a) Training on older news"); ax1.set_ylim(0.44, 0.8); ax1.grid(alpha=.3); ax1.legend(loc="upper left", frameon=False)
xs = list(range(len(WS))); xd = len(WS) + 0.6
cols = {300: "#4472c4", 1000: "#ed7d31", 2400: "#70ad47"}
for n in NS:
    ax2.plot(xs, [W[(n, w)] for w in WS], "o-", color=cols[n], ms=3.5, label=f"{n:,} new (2025) links")
    ax2.plot([xd], [W[(n, "decay")]], marker="*", ms=8, color=cols[n], ls="none")
ax2.axvline(len(WS) - 0.2, color="grey", lw=0.6, ls=":")
ax2.set_xticks(xs + [xd], [str(w) for w in WS] + ["age\ndecay"])
ax2.set_xlabel("weight of 2018–2024 links"); ax2.set_ylabel("accuracy on 2025 links")
ax2.set_title("(b) Mixing in old data"); ax2.grid(alpha=.3); ax2.legend(loc="lower left", frameon=False)
plt.tight_layout()
os.makedirs("figures", exist_ok=True); plt.savefig("figures/drift_fig.pdf")
