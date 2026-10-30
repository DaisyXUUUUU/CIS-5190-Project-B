"""Step 3: dedupe scraped links against the provided data and merge everything.

url_train.csv is kept exactly as it is (all 4800 rows, same order). Only scraped
links are filtered. A scraped link is dropped when
  - it is not a Fox/NBC link, or nothing is left of it after cleaning
  - the same URL is already in url_train.csv or earlier in the scraped data
  - its cleaned headline (what the model sees) is already in url_train.csv or
    earlier in the scraped data, since it would be the same training example
With --balance, scraped Fox and NBC links are downsampled to the same count.

Writes (all with full URLs, so prepare_data / train.py read them directly):
  data/scraped_new.csv  url, lastmod: the new links only (run eda.py on it)
  data/train_full.csv   url: url_train.csv rows first, then the new links

Usage: python data/build_dataset.py [--scraped data/scraped/*_urls.csv] [--balance]
"""
from __future__ import annotations

import argparse
import glob
import os

import pandas as pd

from common import ROOT
from features import extract_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provided", default=os.path.join(ROOT, "url_train.csv"))
    parser.add_argument("--scraped", nargs="*", default=sorted(glob.glob(os.path.join(ROOT, "data", "scraped", "*_urls.csv"))))
    parser.add_argument("--balance", action="store_true", help="equal number of new Fox and NBC links")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default=os.path.join(ROOT, "data"))
    args = parser.parse_args()

    provided = pd.read_csv(args.provided, keep_default_na=False)
    known_urls = set(provided.url.str.strip())
    known_texts = set(extract_features(provided.url).text)

    raw = pd.concat([pd.read_csv(p, keep_default_na=False) for p in args.scraped], ignore_index=True)
    new = extract_features(raw.url)
    new["lastmod"] = raw["lastmod"].values
    steps = [("scraped", len(new))]
    new = new[new.label.isin(["FoxNews", "NBC"]) & ~new.is_empty]
    steps.append(("Fox/NBC, non-empty headline", len(new)))
    new = new[~new.url.isin(known_urls)].drop_duplicates("url")
    steps.append(("URL not seen before", len(new)))
    new = new[~new.text.isin(known_texts)].drop_duplicates("text")
    steps.append(("headline not seen before", len(new)))
    if args.balance:
        n = new.label.value_counts().min()
        new = new.groupby("label", group_keys=False).apply(lambda g: g.sample(n, random_state=args.seed)).sort_index()
        steps.append(("balanced", len(new)))

    new[["url", "lastmod"]].to_csv(os.path.join(args.outdir, "scraped_new.csv"), index=False)
    full = pd.concat([provided[["url"]], new[["url"]]], ignore_index=True)
    full.to_csv(os.path.join(args.outdir, "train_full.csv"), index=False)

    for name, n in steps:
        print(f"{name:<30} {n}")
    print(f"\nnew links by source:\n{new.label.value_counts().to_string()}")
    print(f"train_full.csv: {len(provided)} provided + {len(new)} new = {len(full)} rows")


if __name__ == "__main__":
    main()
