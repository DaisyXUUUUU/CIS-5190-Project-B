"""Exploratory statistics and figures for the report's data section.

Reads any CSV of full URLs (default url_train.csv) and writes figures + a summary to
--outdir. Run it once per dataset to compare provided vs scraped links.

Usage: python data/eda.py [--csv url_train.csv] [--outdir data/eda/provided]
"""
from __future__ import annotations

import argparse
import os
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import ROOT  # noqa: E402
from features import extract_features  # noqa: E402

STOPWORDS = set(
    "a an the of to in on for and or is are was were be by with at from as it its this that "
    "after over into about how why what who new s".split()
)
COLORS = {"FoxNews": "#c0392b", "NBC": "#2471a3"}


def top_words(texts: pd.Series, k: int) -> Counter:
    c = Counter(w for t in texts for w in t.lower().split() if w not in STOPWORDS)
    return Counter(dict(c.most_common(k)))


def distinctive_words(df: pd.DataFrame, k: int = 15, min_count: int = 10) -> dict:
    """Words most skewed toward each source (smoothed log-ratio of frequencies)."""
    counts = {l: Counter(w for t in g.text for w in t.lower().split()) for l, g in df.groupby("label")}
    fox, nbc = counts["FoxNews"], counts["NBC"]
    nf, nn = sum(fox.values()), sum(nbc.values())
    vocab = [w for w in set(fox) | set(nbc) if fox[w] + nbc[w] >= min_count and w not in STOPWORDS]
    score = {w: np.log((fox[w] + 1) / nf) - np.log((nbc[w] + 1) / nn) for w in vocab}
    ranked = sorted(vocab, key=score.get)
    return {"FoxNews": ranked[::-1][:k], "NBC": ranked[:k]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=os.path.join(ROOT, "url_train.csv"), help="any CSV with a 'url' column")
    parser.add_argument("--outdir", default=os.path.join(ROOT, "data", "eda", "provided"))
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    df = extract_features(pd.read_csv(args.csv, keep_default_na=False)["url"])
    df = df[~df.dup_text & ~df.is_empty]

    # 1. Headline length by source
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.arange(0, df.n_words.max() + 2)
    for label, g in df.groupby("label"):
        ax.hist(g.n_words, bins=bins, alpha=0.6, label=f"{label} (mean {g.n_words.mean():.1f})", color=COLORS[label])
    ax.set_xlabel("words in cleaned headline")
    ax.set_ylabel("links")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "headline_length.png"), dpi=150)

    # 2. Sections by source (analysis only; sections are removed from test input)
    sec = df.assign(section=df.section.replace("", "(none)")).groupby(["section", "label"]).size().unstack(fill_value=0)
    sec = sec.loc[sec.sum(axis=1).sort_values(ascending=False).index[:15]]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sec[::-1].plot.barh(stacked=True, ax=ax, color=[COLORS[c] for c in sec.columns])
    ax.set_xlabel("links")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "sections.png"), dpi=150)

    # 3. Most distinctive words per source
    dist = distinctive_words(df)

    lines = [
        f"rows used (deduplicated, non-empty): {len(df)}",
        df.label.value_counts().to_string(),
        "",
        "mean headline length (words): "
        + ", ".join(f"{l} {g.n_words.mean():.2f}" for l, g in df.groupby("label")),
        f"video links: " + ", ".join(f"{l} {g.is_video.sum()}" for l, g in df.groupby("label")),
        "",
    ]
    for label, g in df.groupby("label"):
        lines.append(f"top words {label}: " + ", ".join(f"{w}({n})" for w, n in top_words(g.text, 20).items()))
    lines.append("")
    for label, words in dist.items():
        lines.append(f"most distinctive {label}: " + ", ".join(words))
    summary = "\n".join(lines)
    with open(os.path.join(args.outdir, "summary.txt"), "w") as f:
        f.write(summary + "\n")
    print(summary)
    print(f"\nfigures written to {args.outdir}")


if __name__ == "__main__":
    main()
