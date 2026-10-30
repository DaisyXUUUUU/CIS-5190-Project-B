"""Break each full URL into analysis features. The input CSV is never modified.

Adds one row per input URL (same order, nothing dropped):
  label     FoxNews / NBC, read from the website name
  section   first path segment, e.g. 'politics' (analysis only: removed from test input)
  is_video  '/video/' link
  text      cleaned headline, exactly what the model sees at test time
  n_words   words in text
  is_empty  nothing left after cleaning
  short     <= 2 words (e.g. 'calendar', 'slideshow')
  dup_text  the same cleaned headline appeared earlier in the file

Usage: python data/features.py --csv url_train.csv --out data/features/url_train_features.csv
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from common import ROOT, clean_headline, is_video, label_of, section_of


def extract_features(urls: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"url": urls.astype(str).str.strip()})
    df["label"] = df.url.map(label_of)
    df["section"] = df.url.map(section_of)
    df["is_video"] = df.url.map(is_video)
    df["text"] = df.url.map(clean_headline)
    df["n_words"] = df.text.str.split().str.len().fillna(0).astype(int)
    df["is_empty"] = df.n_words == 0
    df["short"] = df.n_words <= 2
    df["dup_text"] = df.text.duplicated(keep="first")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=os.path.join(ROOT, "url_train.csv"))
    parser.add_argument("--out", default=os.path.join(ROOT, "data", "features", "url_train_features.csv"))
    args = parser.parse_args()

    df = extract_features(pd.read_csv(args.csv, keep_default_na=False)["url"])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)

    conflicts = df[~df.is_empty].groupby("text").label.nunique()
    print(f"rows: {len(df)}  -> {args.out}")
    print(df.label.value_counts().to_string())
    print(f"duplicate URLs:              {df.url.duplicated().sum()}")
    print(f"duplicate cleaned headlines: {df.dup_text.sum()}")
    print(f"headlines with both labels:  {(conflicts > 1).sum()}")
    print(f"short (<=2 words):           {df.short.sum()}")
    print(f"empty after cleaning:        {df.is_empty.sum()}")


if __name__ == "__main__":
    main()
