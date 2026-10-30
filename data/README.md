# Data pipeline (Project B)

All headline cleaning uses `_slug_to_text` from `tfidf_lr/preprocess.py`, the same rule as the leaderboard input (last path segment only, no site, no section, no words containing digits).

`url_train.csv` is never modified. Every output below keeps full URLs, so `prepare_data` / `train.py` can read it directly.

| Step | Command | Output |
|---|---|---|
| 1. Features of provided data | `python data/features.py` | `data/features/url_train_features.csv`: one row per URL with label, section, cleaned headline, length, duplicate flags |
| 2. EDA of provided data | `python data/eda.py` | `data/eda/provided/` (summary.txt, headline_length.png, sections.png) |
| 3. Scrape new links (run locally) | `python data/scrape_sitemaps.py --site fox --start 2023-01 --end 2025-12` and the same with `--site nbc` | `data/scraped/<site>_urls.csv` + request log `.log` |
| 4. Dedupe new links + merge | `python data/build_dataset.py --balance` | `data/scraped_new.csv` (new links only, deduped by URL and by cleaned headline against url_train and each other), `data/train_full.csv` (all 4800 provided rows + new links) |
| 5. EDA of new data | `python data/eda.py --csv data/scraped_new.csv --outdir data/eda/scraped` | `data/eda/scraped/` |
| 6. Check it helps | `cd tfidf_lr && python train.py --csv ../data/train_full.csv --cv` | compare with CV on `url_train.csv` |

## Findings on url_train.csv (steps 1–2)
- 4800 links, FoxNews 2372 / NBC 2428, no duplicate URLs.
- 130 cleaned headlines are duplicates (no label conflicts) → 4670 unique headlines (rows are kept in url_train.csv; dedupe happens at training time if wanted).
- 60 headlines have ≤ 2 words (e.g. `calendar`, `slideshow`).
- Fox headlines are longer: 10.7 vs 7.7 words on average.
- All 773 `/video/` links are NBC; sections differ a lot by source (NBC: select, now, nightly-news, slideshow; Fox: us, media, entertainment, live-news). Sections are removed at test time, but the scraped data should roughly follow the same section mix.

## Scraper notes (for the report)
- Reads only `robots.txt` and the XML sitemaps it lists, never article pages; respects `Disallow`.
- 1.5 s delay + random jitter between requests, exponential backoff on errors and HTTP 429.
- Sitemaps and URLs outside the `--start`/`--end` months are skipped; tag/author/category pages are filtered.
- Every request is logged with time and status in `<out>.log`, so request counts and dates can be reported. Re-running resumes where it stopped.
