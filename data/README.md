# Data pipeline (Project B)

All headline cleaning uses `_slug_to_text` from `tfidf_lr/preprocess.py`, the same rule as the leaderboard input (last path segment only, no site, no section, no words containing digits).

| Step | Command | Output |
|---|---|---|
| 1. Clean provided data | `python data/clean_train.py` | `data/clean_train.csv` (all 4800 rows, with `dup_text` / `short` / `is_empty` flags) |
| 2. EDA | `python data/eda.py` | `data/eda/summary.txt`, `headline_length.png`, `sections.png` |
| 3. Scrape new links (run locally) | `python data/scrape_sitemaps.py --site fox --start 2023-01 --end 2025-12` and the same with `--site nbc` | `data/scraped/<site>_urls.csv` + request log `.log` |
| 4. Merge + dedupe | `python data/build_dataset.py --balance` | `data/train_full.csv`, `data/train_full_urls.csv` |
| 5. Check it helps | `cd tfidf_lr && python train.py --csv ../data/train_full_urls.csv --cv` | compare with CV on `url_train.csv` |

## Findings on url_train.csv (step 1–2)
- 4800 links, FoxNews 2372 / NBC 2428, no duplicate URLs.
- 130 cleaned headlines are duplicates (no label conflicts) → 4670 unique rows.
- 60 headlines have ≤ 2 words (e.g. `calendar`, `slideshow`).
- Fox headlines are longer: 10.7 vs 7.7 words on average.
- All 773 `/video/` links are NBC; sections differ a lot by source (NBC: select, now, nightly-news, slideshow; Fox: us, media, entertainment, live-news). Sections are removed at test time, but the scraped data should roughly follow the same section mix.

## Scraper notes (for the report)
- Reads only `robots.txt` and the XML sitemaps it lists, never article pages; respects `Disallow`.
- 1.5 s delay + random jitter between requests, exponential backoff on errors and HTTP 429.
- Sitemaps and URLs outside the `--start`/`--end` months are skipped; tag/author/category pages are filtered.
- Every request is logged with time and status in `<out>.log`, so request counts and dates can be reported. Re-running resumes where it stopped.
