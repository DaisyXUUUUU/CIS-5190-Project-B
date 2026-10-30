"""Analysis of the provided url_train.csv (the file itself is never modified).

1. Breaks each full URL into features: label, section, is_video, cleaned headline
   (same rule as the leaderboard input, via tfidf_lr/preprocess.py), word count,
   and short / empty / duplicate flags. Saved as url_train_features.csv.
2. Writes summary statistics and figures for the report.

Usage: python data/analysis.py [--csv url_train.csv] [--outdir data/analysis]
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from urllib.parse import urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tfidf_lr"))
from preprocess import _label_from_host, _slug_to_text  # noqa: E402

STOPWORDS = set(
    "a an the of to in on for and or is are was were be by with at from as it its this that "
    "after over into about how why what who new s".split()
)
COLORS = {"FoxNews": "#c0392b", "NBC": "#2471a3"}


def section_of(path: str) -> str:
    """First path segment (e.g. 'politics'). Removed from test input, so analysis only."""
    parts = [p for p in path.split("/") if p]
    return parts[0] if len(parts) > 1 else ""


def extract_features(urls: pd.Series) -> pd.DataFrame:
    """One row per URL, same order, nothing dropped."""
    df = pd.DataFrame({"url": urls.astype(str).str.strip()})
    parsed = df.url.map(urlparse)
    df["label"] = parsed.map(lambda p: _label_from_host(p.netloc))
    df["section"] = parsed.map(lambda p: section_of(p.path))
    df["is_video"] = parsed.map(lambda p: "/video/" in p.path)
    df["text"] = parsed.map(lambda p: _slug_to_text(p.path))
    df["n_words"] = df.text.str.split().str.len().fillna(0).astype(int)
    df["is_empty"] = df.n_words == 0
    df["short"] = df.n_words <= 2
    df["dup_text"] = df.text.duplicated(keep="first")
    return df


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


def plot_headline_length(df: pd.DataFrame, path: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.arange(0, df.n_words.max() + 2)
    for label, g in df.groupby("label"):
        ax.hist(g.n_words, bins=bins, alpha=0.6, label=f"{label} (mean {g.n_words.mean():.1f})", color=COLORS[label])
    ax.set_xlabel("words in cleaned headline")
    ax.set_ylabel("links")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def plot_sections(df: pd.DataFrame, path: str, top: int = 15) -> None:
    sec = df.assign(section=df.section.replace("", "(none)")).groupby(["section", "label"]).size().unstack(fill_value=0)
    sec = sec.loc[sec.sum(axis=1).sort_values(ascending=False).index[:top]]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sec[::-1].plot.barh(stacked=True, ax=ax, color=[COLORS[c] for c in sec.columns])
    ax.set_xlabel("links")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def summarize(all_rows: pd.DataFrame, df: pd.DataFrame) -> str:
    conflicts = all_rows[~all_rows.is_empty].groupby("text").label.nunique()
    lines = [
        f"rows in file: {len(all_rows)}",
        all_rows.label.value_counts().to_string(),
        f"duplicate URLs: {all_rows.url.duplicated().sum()}",
        f"duplicate cleaned headlines: {all_rows.dup_text.sum()}",
        f"headlines with both labels: {(conflicts > 1).sum()}",
        f"short (<=2 words): {all_rows.short.sum()}",
        f"empty after cleaning: {all_rows.is_empty.sum()}",
        "",
        f"unique non-empty headlines (used below): {len(df)}",
        "mean headline length (words): " + ", ".join(f"{l} {g.n_words.mean():.2f}" for l, g in df.groupby("label")),
        "video links: " + ", ".join(f"{l} {g.is_video.sum()}" for l, g in df.groupby("label")),
        "",
    ]
    for label, g in df.groupby("label"):
        lines.append(f"top words {label}: " + ", ".join(f"{w}({n})" for w, n in top_words(g.text, 20).items()))
    lines.append("")
    for label, words in distinctive_words(df).items():
        lines.append(f"most distinctive {label}: " + ", ".join(words))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=os.path.join(ROOT, "url_train.csv"), help="any CSV with a 'url' column")
    parser.add_argument("--outdir", default=os.path.join(ROOT, "data", "analysis"))
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    all_rows = extract_features(pd.read_csv(args.csv, keep_default_na=False)["url"])
    all_rows.to_csv(os.path.join(args.outdir, "url_train_features.csv"), index=False)

    df = all_rows[~all_rows.dup_text & ~all_rows.is_empty]
    plot_headline_length(df, os.path.join(args.outdir, "headline_length.png"))
    plot_sections(df, os.path.join(args.outdir, "sections.png"))

    summary = summarize(all_rows, df)
    with open(os.path.join(args.outdir, "summary.txt"), "w") as f:
        f.write(summary + "\n")
    print(summary)
    print(f"\noutputs written to {args.outdir}")


if __name__ == "__main__":
    main()
