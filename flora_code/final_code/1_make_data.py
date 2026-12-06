"""Step 1: build the weighted training set used by every part of v15.

    python 1_make_data.py [path/to/train_full_v3.csv]        # -> data/train_v15_weighted.csv

- Input: train_full_v3.csv (64,112 links: 4,800 course links + three rounds of scraped links; columns url, origin, lastmod).
- Each link -> headline words with submission/preprocess.py (same transformation as the leaderboard's _hide_answers;
  checked link by link on all 68,069 links we have: identical). Label from the website name.
- Dropped: headlines shorter than 3 words, and repeated (headline, label) pairs.
- Sample weight: course links x3 (closest to the test set), links from before 2023 x0.1 (older news drifts away from
  the test period), everything else x1. Course links have no date and count as 2025.
Output: 63,634 rows (headline, label 0 = Fox / 1 = NBC, weight, origin, month).
"""
import csv
import os
import sys
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "submission"))
from preprocess import headline_text  # noqa: E402

src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data", "train_full_v3.csv")
out = os.path.join(HERE, "data", "train_v15_weighted.csv")
os.makedirs(os.path.dirname(out), exist_ok=True)

seen, rows = set(), []
for r in csv.DictReader(open(src, newline="", encoding="utf-8")):
    host = urlparse(r["url"].strip()).netloc.lower()
    label = 1 if "nbcnews" in host else 0 if "foxnews" in host else None
    h = headline_text(r["url"])
    if label is None or len(h.split()) < 3 or (h, label) in seen:
        continue
    seen.add((h, label))
    month = (r["lastmod"] or "")[:7]
    year = int(month[:4]) if month else 2025
    weight = 3.0 if r["origin"] == "provided" else (0.1 if year < 2023 else 1.0)
    rows.append((h, label, weight, r["origin"], month))

with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["headline", "label", "weight", "origin", "month"])
    w.writerows(rows)
counts = {}
for row in rows:
    counts[row[2]] = counts.get(row[2], 0) + 1
print(f"{len(rows)} headlines -> {out}; weights {counts}")
