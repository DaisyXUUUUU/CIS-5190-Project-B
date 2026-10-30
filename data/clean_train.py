"""Step 1: clean the provided url_train.csv and write data/clean_train.csv.

Every input row is kept; problem rows are flagged instead of dropped so we can
decide later (in training / error analysis) what to do with them:
  - dup_text: the cleaned headline already appeared earlier in the file
  - short:    the cleaned headline has <= 2 words (e.g. 'calendar', 'slideshow')
  - is_empty: nothing is left after cleaning

Usage: python data/clean_train.py [--csv url_train.csv] [--out data/clean_train.csv]
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from common import ROOT, clean_headline, is_video, label_of, section_of


def clean(urls: pd.Series, origin: str) -> pd.DataFrame:
    df = pd.DataFrame({"url": urls.astype(str).str.strip()})
    df["label"] = df.url.map(label_of)
    df["section"] = df.url.map(section_of)
    df["is_video"] = df.url.map(is_video)
    df["text"] = df.url.map(clean_headline)
    df["n_words"] = df.text.str.split().str.len().fillna(0).astype(int)
    df["is_empty"] = df.n_words == 0
    df["short"] = df.n_words <= 2
    df["dup_text"] = df.text.duplicated(keep="first")
    df["origin"] = origin
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=os.path.join(ROOT, "url_train.csv"))
    parser.add_argument("--out", default=os.path.join(ROOT, "data", "clean_train.csv"))
    args = parser.parse_args()

    df = clean(pd.read_csv(args.csv)["url"], origin="provided")
    df.to_csv(args.out, index=False)

    conflicts = df[~df.is_empty].groupby("text").label.nunique()
    print(f"rows: {len(df)}  -> {args.out}")
    print(df.label.value_counts().to_string())
    print(f"duplicate URLs:            {df.url.duplicated().sum()}")
    print(f"duplicate cleaned headlines: {df.dup_text.sum()}")
    print(f"headlines with both labels:  {(conflicts > 1).sum()}")
    print(f"short (<=2 words):           {df.short.sum()}")
    print(f"empty after cleaning:        {df.is_empty.sum()}")
    print(f"unique usable rows:          {(~df.dup_text & ~df.is_empty).sum()}")


if __name__ == "__main__":
    main()
