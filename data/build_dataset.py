"""Step 3: merge url_train.csv with scraped links into one training set.

Rules (all applied to the cleaned headline, i.e. what the model actually sees):
  - drop links whose headline is empty after cleaning
  - drop duplicates; the provided data wins over scraped data
  - optionally downsample so both sources have the same number of scraped rows

Writes
  data/train_full.csv      url, label, text, section, lastmod, origin  (for analysis / HF)
  data/train_full_urls.csv url only, works with tfidf_lr/train.py --csv

Usage: python data/build_dataset.py [--scraped data/scraped/*.csv] [--balance]
"""
from __future__ import annotations

import argparse
import glob
import os

import pandas as pd

from clean_train import clean
from common import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provided", default=os.path.join(ROOT, "url_train.csv"))
    parser.add_argument("--scraped", nargs="*", default=sorted(glob.glob(os.path.join(ROOT, "data", "scraped", "*_urls.csv"))))
    parser.add_argument("--balance", action="store_true", help="equal number of scraped Fox and NBC rows")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=os.path.join(ROOT, "data", "train_full.csv"))
    args = parser.parse_args()

    provided = clean(pd.read_csv(args.provided)["url"], origin="provided")
    provided["lastmod"] = ""
    parts = [provided]
    for path in args.scraped:
        raw = pd.read_csv(path, keep_default_na=False)
        part = clean(raw["url"], origin=os.path.basename(path))
        part["lastmod"] = raw["lastmod"].values
        parts.append(part)
        print(f"{path}: {len(part)} links")

    df = pd.concat(parts, ignore_index=True)
    df = df[~df.is_empty & df.label.isin(["FoxNews", "NBC"])]
    df = df.drop_duplicates("text", keep="first")  # provided rows come first

    if args.balance:
        scraped = df[df.origin != "provided"]
        n = scraped.label.value_counts().min()
        scraped = scraped.groupby("label", group_keys=False).apply(lambda g: g.sample(n, random_state=args.seed))
        df = pd.concat([df[df.origin == "provided"], scraped])

    cols = ["url", "label", "text", "section", "lastmod", "origin"]
    df[cols].to_csv(args.out, index=False)
    df[["url"]].to_csv(args.out.replace(".csv", "_urls.csv"), index=False)
    print(f"\n{len(df)} unique rows -> {args.out}")
    print(df.groupby(["origin", "label"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
