"""Step 2b: top up the scraped data, without touching anything that already exists.

scrape.py (run 2026-10-30) kept at most 200-250 links per sitemap and stopped at
10000 links per site, so a lot was left unread. This script fills those gaps:
  - sitemaps scrape.py never read (NBC: ~30 monthly sitemaps it never reached,
    Fox: article pages 51-80, i.e. roughly 2021-2022, if --start is set that early), read first;
  - more links from sitemaps scrape.py already read (it sampled 200-250 of up to
    5000 each), e.g. NBC sitemap-select.xml and the slideshow sitemaps;
  - sections that are rare in the scraped data compared with url_train.csv
    (--prefer, e.g. NBC select / slideshow / world, Fox live-news) get their own
    quota per sitemap, on top of the normal quota.

It reuses scrape.py's polite fetcher (robots.txt, delay + jitter, back-off) and
only reads XML sitemaps, never article pages.

Default --start is 2023-01: on 2026-11-09, adding the 2021-2022 links lowered CV accuracy on
url_train (NB-LR, 0.837 -> 0.815), while the 2023-2025 links raised it (0.837 -> 0.841).

What it never changes: scraped/*.csv, train_full.csv, url_train.csv.
It only reads them, to skip every URL and every cleaned headline we already have.
New links go to a separate folder: scraped_more/<site>_urls.csv (+ .log, .done).
Interrupt and rerun the same command to resume.

Usage, inside new-data/ (standard library only):
  python3 scrape_more.py --site nbc --max-requests 5     # quick trial
  python3 scrape_more.py --site nbc
  python3 scrape_more.py --site fox
"""
from __future__ import annotations

import argparse
import csv
import html
import os
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter
from urllib.parse import unquote, urlparse
import urllib.robotparser

from scrape import (SITES, SKIP_PATH, USER_AGENT, fetch, has_headline, in_range, month_of, page_ok,
                    parse_sitemap)

HERE = os.path.dirname(os.path.abspath(__file__))
# Sections whose share in scraped/ is far below their share in url_train.csv (checked 2026-11-09):
# NBC select 0.9% vs 9.1%, slideshow 0% vs 4.2%, world 0.8% vs 3.1%; Fox live-news 0.7% vs 2.5%.
TOPUP_DEFAULTS = {
    "fox": {"max_page": 80, "per_sitemap": 250, "prefer": "live-news", "video_per_sitemap": 0},
    "nbc": {"max_page": None, "per_sitemap": 200, "prefer": "select,slideshow,world", "video_per_sitemap": 40},
}
# NBC video links are already a bit over-represented (scraped/ 41% of NBC vs 34% in url_train),
# and a video sitemap has ~1000 links, so video sitemaps get a smaller quota.
_SPLIT = re.compile(r"[-_\s]+")


def headline_text(url: str) -> str:
    """Same cleaning rule as preprocess.py (leaderboard input): last path segment, no digit words."""
    segs = [x for x in urlparse(url).path.split("/") if x]
    tail = segs[-1] if segs else ""
    tail = tail.rsplit(".", 1)[0] if tail.endswith((".html", ".htm")) else tail
    tail = unquote(html.unescape(tail)).lower()
    return " ".join(w for w in _SPLIT.split(tail) if w and not any(c.isdigit() for c in w))


def section(url: str) -> str:
    segs = [x for x in urlparse(url).path.split("/") if x]
    return segs[0] if len(segs) > 1 else ""


def read_urls(path: str, col: str = "url") -> list[str]:
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [row[col] for row in csv.DictReader(f) if row.get(col)]


def find_existing() -> list[str]:
    """Every file whose URLs we must not collect again (missing files are skipped)."""
    names = ["scraped/fox_urls.csv", "scraped/nbc_urls.csv", "../train_full.csv", "../url_train.csv",
             "url_train.csv", "../../url_train.csv"]
    return [os.path.normpath(os.path.join(HERE, n)) for n in names if os.path.exists(os.path.join(HERE, n))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--site", choices=SITES, required=True)
    p.add_argument("--start", default="2023-01", help="first month to keep, YYYY-MM")
    p.add_argument("--end", default="2025-12", help="last month to keep, YYYY-MM")
    p.add_argument("--delay", type=float, default=1.5, help="seconds between requests")
    p.add_argument("--max-urls", type=int, default=10000)
    p.add_argument("--max-requests", type=int, default=2000)
    p.add_argument("--per-sitemap", type=int, default=None, help="max links kept from one sitemap, normal sections")
    p.add_argument("--video-per-sitemap", type=int, default=None, help="max links kept from one video sitemap")
    p.add_argument("--prefer", default=None, help="comma-separated sections with their own extra quota per sitemap")
    p.add_argument("--max-page", type=int, default=None, help="skip '?page=N' sitemaps with N above this")
    p.add_argument("--no-reread", action="store_true", help="only read sitemaps scrape.py never read")
    p.add_argument("--ignore-done", action="store_true",
                   help="read sitemaps again even if an earlier scrape_more run finished them (to take more links)")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    for key, value in TOPUP_DEFAULTS[args.site].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    prefer = {s for s in args.prefer.split(",") if s}

    base = SITES[args.site]
    host = urlparse(base).netloc
    out = os.path.join(HERE, "scraped_more", f"{args.site}_urls.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    # Everything we already have: URLs and cleaned headlines (same dedupe as data_profile.ipynb).
    existing = find_existing()
    seen_urls, seen_heads = set(), set()
    for path in existing + ([out] if os.path.exists(out) else []):
        for u in read_urls(path):
            seen_urls.add(u)
            seen_heads.add(headline_text(u))
    print(f"already have {len(seen_urls)} URLs / {len(seen_heads)} headlines from: "
          + ", ".join(os.path.relpath(x, HERE) for x in existing))

    # Sitemaps scrape.py already read: read again only after all unread ones (to take more links).
    old_done = set()
    old_done_file = os.path.join(HERE, "scraped", f"{args.site}_urls.csv.done")
    if os.path.exists(old_done_file):
        with open(old_done_file) as f:
            old_done = set(f.read().split())
    done = set()
    if os.path.exists(out + ".done"):
        with open(out + ".done") as f:
            done = set(f.read().split())
    if args.ignore_done:  # a new pass: earlier scrape_more sitemaps become re-reads too
        old_done |= done
        done = set()
    rng = random.Random(args.seed)

    new_file = not os.path.exists(out)
    with open(out, "a", newline="") as fo, open(out + ".log", "a", newline="") as fl, open(out + ".done", "a") as fd:
        writer, log = csv.writer(fo), csv.writer(fl)
        if new_file:
            writer.writerow(["url", "lastmod", "sitemap"])

        robots = urllib.robotparser.RobotFileParser()
        robots_txt = fetch(base + "/robots.txt", args.delay, log)
        robots.parse((robots_txt or b"").decode("utf-8", "replace").splitlines())
        fresh = list(robots.site_maps() or [base + "/sitemap.xml"])  # unread (or index) sitemaps
        reread = []                                                    # read by scrape.py before

        n_requests, n_new, by_section = 0, 0, Counter()
        while (fresh or reread) and n_new < args.max_urls and n_requests < args.max_requests:
            pool = fresh if fresh else reread
            sitemap = pool.pop(rng.randrange(len(pool)))
            if sitemap in done or not robots.can_fetch(USER_AGENT, sitemap):
                continue
            body = fetch(sitemap, args.delay, log)
            n_requests += 1
            if body is None:
                print(f"[{n_requests} req] {sitemap} -> request failed, see log")
                continue
            try:
                entries = list(parse_sitemap(body))
            except ET.ParseError:
                print(f"[{n_requests} req] {sitemap} -> not XML, skipped")
                continue

            children = [loc for kind, loc, _ in entries if kind == "index"]
            for c in children:
                if not in_range(month_of(c), args.start, args.end) or not page_ok(c, args.max_page):
                    continue
                if args.site == "fox" and "video" in c:  # Fox video links have no headline words
                    continue
                if c in old_done:
                    if not args.no_reread:
                        reread.append(c)
                else:
                    fresh.append(c)

            normal, preferred, why = [], [], Counter()
            for kind, loc, lastmod in entries:
                if kind == "index":
                    continue
                parsed = urlparse(loc)
                head = headline_text(loc)
                if host not in parsed.netloc:
                    why["other site"] += 1
                elif SKIP_PATH.search(parsed.path):
                    why["listing page"] += 1
                elif not has_headline(parsed.path) or not head:
                    why["no headline"] += 1
                elif loc in seen_urls:
                    why["already have URL"] += 1
                elif head in seen_heads:
                    why["already have headline"] += 1
                elif not in_range(month_of(lastmod), args.start, args.end):
                    why["date out of range"] += 1
                else:
                    (preferred if section(loc) in prefer else normal).append((loc, lastmod, head))
            kept = []
            cap = args.video_per_sitemap if "video" in sitemap else args.per_sitemap
            for group in (preferred, normal):
                if len(group) > cap:
                    why["over quota"] += len(group) - cap
                    group = rng.sample(group, cap)
                kept += group
            n_kept = 0
            for loc, lastmod, head in kept:
                if head in seen_heads:  # duplicate headline inside this sitemap
                    continue
                n_kept += 1
                writer.writerow([loc, lastmod, sitemap])
                seen_urls.add(loc)
                seen_heads.add(head)
                by_section[section(loc)] += 1
                n_new += 1
            if not children:
                fd.write(sitemap + "\n")
                done.add(sitemap)
            fo.flush()
            fd.flush()
            tag = "reread" if sitemap in old_done else "new"
            info = f"{len(children)} sitemaps listed" if children else f"{len(entries)} links, kept {n_kept} ({len(preferred)} preferred found)"
            if why:
                info += " | skipped: " + ", ".join(f"{k} {v}" for k, v in why.most_common())
            print(f"[{n_requests} req, {tag}] {sitemap} -> {info} | total {n_new}, queue {len(fresh)}+{len(reread)}")

    print(f"\ndone: {n_new} new URLs in {n_requests} requests -> {out}")
    print("new links by section: " + ", ".join(f"{k or '(none)'}({v})" for k, v in by_section.most_common(12)))


if __name__ == "__main__":
    main()
