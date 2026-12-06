# CIS 5190 Project B: Fox News vs. NBC News from the URL headline

Code by Daisy Xu for two parts of the final report:

- **Section 2, Data Collection and Curation:** scraping the sitemaps of both outlets, cleaning and
  deduplication, and the final training set `train_full_v3.csv` (64,112 links) with its train / validation split.
- **Section 5.2, Exploratory analysis of temporal drift:** a separate year-balanced dataset (2018–2025, 24,000 links)
  and the experiments behind Figure `drift_fig.pdf` and the numbers in that section.
- **Model V1:** TF-IDF + logistic regression on the provided links, leaderboard 0.818 (`model_v1_tfidf_lr/`).
- **Model V5 (Phase 3):** fine-tuned RoBERTa-base + NB-SVM with stacking, leaderboard 0.92475
  (code only, see `model_v5/README.md`).

The final dataset is also on Hugging Face: https://huggingface.co/datasets/DaisyXu526/fox-nbc-headlines

## Folder layout

```
.
├── README.md
├── requirements.txt
├── data/                                  Report Section 2
│   ├── url_train.csv                      provided data (4,800 links, unchanged)
│   ├── build_dataset.ipynb                cleaning, deduplication, merge, statistics, train/val split
│   ├── train_full_v3.csv                  output: final dataset (url, origin, lastmod)
│   └── scraping/
│       ├── scrape.py                      round 1 scraper
│       ├── scrape_more.py                 rounds 2 and 3 (top-up scraper, reuses scrape.py)
│       ├── scraped/                       round 1 output: <site>_urls.csv + request log
│       └── scraped_more/                  rounds 2-3 output: <site>_urls.csv + request log
├── model_v1_tfidf_lr/                     Model V1 (TF-IDF + logistic regression), see its README
├── model_v5/                              Model V5 (RoBERTa-base + NB-SVM), code only, see its README
└── drift/                                 Report Section 5.2
    ├── scrape_drift.py                    builds the year-balanced drift dataset
    ├── drift_dataset.csv                  24,000 links, 2018-2025, 1,500 per outlet per year
    ├── drift_verify.csv                   date check on 100 random articles
    ├── drift_analysis.ipynb               all drift experiments and the report figure
    └── figures/drift_fig.pdf (.png)       report figure
```

## Setup

Python 3.10 or newer. The scrapers use only the standard library; the notebooks need the packages below
(training model V5 additionally needs `torch` and `transformers`):

```bash
pip install -r requirements.txt
```

Both notebooks are saved with their outputs and can be rerun from top to bottom
(`jupyter nbconvert --to notebook --execute --inplace <notebook>`), from their own folder.

## Part 1: training data (report Section 2)

### Scraping (`data/scraping/`)

The scrapers read only `robots.txt` and the XML sitemaps that the sites publish for search engines, never
article pages. One sitemap request returns hundreds to thousands of article URLs with a date. Every request
obeys `robots.txt`, waits 1.5 s plus random jitter, backs off on errors and HTTP 429, and is logged to
`<output>.log`. Listing pages (tag, author, category, show pages) and links whose cleaned headline would be
empty (e.g. Fox video IDs) are skipped. Interrupted runs resume when the same command is run again.

| Round | Command (run inside `data/scraping/`) | What it adds |
|---|---|---|
| 1 | `python3 scrape.py --site fox` and `--site nbc` | 2023–2025, up to 200–250 random links per sitemap, 10,000 per site |
| 2 | `python3 scrape_more.py --site fox --start 2021-01` (same for nbc) | sitemaps round 1 never read (incl. 2021–2022), more links from those it did, extra quota for sections that were rare compared with `url_train.csv` |
| 3 | `python3 scrape_more.py --site nbc --start 2025-01 --per-sitemap 1000 --video-per-sitemap 100 --ignore-done` (same for fox) | more 2025 links |

`scrape_more.py` skips every URL and cleaned headline that is already in `scraped/` or `url_train.csv`, and
appends rounds 2 and 3 to the same files in `scraped_more/`. In total the three rounds made 390 requests
and collected 60,077 links.

The sites block many cloud machines, so the scrapers were run on a personal computer. Scraping again today
returns different links (sitemaps change), which is why the scraped CSVs are included.

### Cleaning, merge and split (`data/build_dataset.ipynb`)

Each link is reduced to the test-time input: keep only the last path segment, split on hyphens, and drop
tokens that contain digits (`how-run-congress-if-you-re-broke-n945371` → `how run congress if you re broke`).
The label comes from the domain. The provided file is left unchanged. A scraped link is dropped if its URL or
its **cleaned headline** is already in the data, which keeps 59,312 of the 60,077 scraped links.

The notebook writes `train_full_v3.csv` (4,800 provided + 59,312 scraped = 64,112 links, 49.4% Fox News) and
reproduces the shipped file byte for byte. Columns: `url` (full raw URL), `origin` (`provided`, or `scraped` /
`scraped2` / `scraped3` for rounds 1–3), `lastmod` (sitemap date, empty for provided links).

It also computes the split used by all models (report Table 1): a provided link is in validation when
`MD5(url) mod 5 == 0` (first 8 hex digits), giving 942 validation links (488 Fox / 454 NBC). The other 3,858
provided links and all 59,312 scraped links are training data (31,167 Fox / 32,003 NBC); no scraped link shares a
URL or cleaned headline with a validation link. During training, links dated 2021–2022 get sample weight 0.3.

## Part 2: temporal drift (report Section 5.2)

### Drift dataset (`drift/scrape_drift.py`)

A separate dataset used only for this analysis, because the training set has uneven years and undated
provided links. Run inside `drift/`:

```bash
python3 scrape_drift.py collect --site nbc
```

```bash
python3 scrape_drift.py collect --site fox
```

```bash
python3 scrape_drift.py build --per-year 1500 --old ../data/url_train.csv ../data/train_full_v3.csv
```

```bash
python3 scrape_drift.py verify --n 50
```

`collect` saves every dated link from the 2018–2025 sitemaps into a pool (`drift_raw/`, about 130 MB, not
included); `build` samples 1,500 links per outlet per year, spread evenly over the 12 months, drops headlines
with fewer than 3 words and duplicate or ambiguous headlines, and writes `drift_dataset.csv` (the `--old`
files are only read, to fill the `in_old_data` flag column); `verify` opens
random articles and compares the sitemap date with the page's `datePublished` (100/100 same year,
99/100 same month).

### Experiments (`drift/drift_analysis.ipynb`)

TF-IDF (word 1–2-grams) + logistic regression, each year split 80/20 (2,400 train / 600 test), averaged over
three random splits. The notebook covers:

1. Train on one year, test on another (same year 0.765 vs. 0.635 across years).
2. Same size, different age: 7,200 links from 2018–2020 reach 0.533 on 2025, 2,400 links from 2025 reach 0.769.
3. The same trend on the provided links (matching sections, balanced accuracy).
4. Few new links plus all 2018–2024 links, at a fixed weight or the age-based weight 0.7^(2025 − year).
5. The report figure, saved to `drift/figures/drift_fig.pdf`.
6. A table that lists each number quoted in the report next to the value the notebook computes.
