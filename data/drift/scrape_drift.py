"""Temporal-drift dataset: Fox News / NBC News links with a date, balanced by year x source.

This dataset is ONLY for the exploratory "temporal drift" study. It is built from scratch and never
reads or changes url_train.csv, train_full*.csv, scraped/ or scraped_more/ (except, optionally,
to add a flag column saying which rows are already in the old data).

Why a new dataset: train_full_v3.csv (the leaderboard training data) only spans 2021-2025, its
4,800 provided rows have no date, and its years are very uneven (2025 alone is about half of it;
Fox/NBC counts differ by year). Here both sites get a date and every (year, source) cell gets the
same number of links, spread evenly over the 12 months.

Where the date comes from (both from sitemaps, no article pages are needed):
  - NBC: one sitemap per month, e.g. /sitemap/nbcnews/sitemap-2021-03-article.xml; the month in the
    file name is the date (its <lastmod> values agreed with it on all 19,899 links checked 2026-11-19).
  - Fox: '?type=articles&page=N' sitemaps, 5000 links per page, newest first; the date is <lastmod>
    (page 67 is about 2021, page 200+ about 2014). <lastmod> is the last-modified time, which can be
    later than the publish date, so 'verify' checks a sample against the article's datePublished.

Three steps, run on your own computer (the sites block cloud machines). Standard library only.

  1. collect: read every sitemap in [--start, --end] and save ALL dated links (the "pool").
       python3 scrape_drift.py collect --site nbc --max-requests 5     # quick trial
       python3 scrape_drift.py collect --site nbc
       python3 scrape_drift.py collect --site fox
     Output: drift_raw/<site>_pool.csv (url, date, month, sitemap) + .log (every request) + .done.
     Interrupt and rerun the same command to resume.

  2. build: sample a balanced dataset from the two pools (no requests).
       python3 scrape_drift.py build --per-year 1500
     Output: drift_dataset.csv and a year x source table on screen. Rerun with other numbers freely.

  3. verify (optional, for the report): fetch a few random article pages and compare the sitemap
     date with the page's datePublished.
       python3 scrape_drift.py verify --n 50
     Output: drift_verify.csv.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import html
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
import urllib.robotparser
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone
from urllib.parse import unquote, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "drift_raw")
SITES = {"fox": "https://www.foxnews.com", "nbc": "https://www.nbcnews.com"}
USER_AGENT = "Mozilla/5.0 (compatible; CIS5190-student-project; polite sitemap reader)"
SKIP_PATH = re.compile(r"/(category|tag|tags|person|author|authors|shows|topic|search|about|contact)(/|$)")
MONTH = re.compile(r"(19\d\d|20\d\d)[-_/]?(0[1-9]|1[0-2])")
_SPLIT = re.compile(r"[-_\s]+")


# ---------------------------------------------------------------- shared helpers

def fetch(url: str, delay: float, log, retries: int = 4) -> bytes | None:
    """GET with a polite delay (+ jitter) before EVERY request and back-off on errors / HTTP 429."""
    for attempt in range(retries):
        time.sleep(delay + random.uniform(0, delay / 2))
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip" or url.endswith(".gz"):
                    body = gzip.decompress(body)
                log.writerow([datetime.now(timezone.utc).isoformat(), url, resp.status, len(body)])
                return body
        except urllib.error.HTTPError as e:
            log.writerow([datetime.now(timezone.utc).isoformat(), url, e.code, 0])
            if e.code in (403, 404, 410):
                return None
            wait = 30 * 2**attempt if e.code == 429 else 5 * 2**attempt
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            log.writerow([datetime.now(timezone.utc).isoformat(), url, f"error: {e}", 0])
            wait = 5 * 2**attempt
        print(f"  retry {attempt + 1}/{retries} in {wait}s: {url}")
        time.sleep(wait)
    return None


def parse_sitemap(body: bytes):
    """Yields ('index'|'url', loc, lastmod), ignoring XML namespaces."""
    root = ET.fromstring(body)
    kind = "index" if root.tag.endswith("sitemapindex") else "url"
    for node in root:
        loc = lastmod = ""
        for child in node.iter():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "loc" and not loc:
                loc = (child.text or "").strip()
            elif tag in ("lastmod", "publication_date") and not lastmod:
                lastmod = (child.text or "").strip()
        if loc:
            yield kind, loc, lastmod


def month_of(text: str) -> str | None:
    m = MONTH.search(text or "")
    return f"{m.group(1)}-{m.group(2)}" if m else None


def headline_text(url: str) -> str:
    """Leaderboard rule (same as preprocess.py): last path segment only, so site name and section
    are gone; drop every word that contains a digit."""
    segs = [x for x in urlparse(url).path.split("/") if x]
    tail = segs[-1] if segs else ""
    tail = tail.rsplit(".", 1)[0] if tail.endswith((".html", ".htm")) else tail
    tail = unquote(html.unescape(tail)).lower()
    return " ".join(w for w in _SPLIT.split(tail) if w and not any(c.isdigit() for c in w))


def section(url: str) -> str:
    segs = [x for x in urlparse(url).path.split("/") if x]
    return segs[0] if len(segs) > 1 else ""


# ---------------------------------------------------------------- step 1: collect

def wanted_child(site: str, loc: str, args) -> bool:
    """Which child sitemaps to open."""
    if site == "nbc":
        # Monthly sitemaps only: sitemap-YYYY-MM-article.xml (+ -video.xml with --nbc-video).
        m = re.search(r"sitemap-(\d{4}-\d{2})-(\w+)\.xml", loc)
        if not m:
            return False
        kinds = {"article", "video"} if args.nbc_video else {"article"}
        return m.group(2) in kinds and args.start <= m.group(1) <= args.end
    # Fox: only the article pages; videos have no headline words, news = current month only.
    return "type=articles" in loc


def fox_page(loc: str) -> int:
    m = re.search(r"[?&]page=(\d+)", loc)
    return int(m.group(1)) if m else 1


def collect(args):
    site, base = args.site, SITES[args.site]
    host = urlparse(base).netloc
    os.makedirs(RAW, exist_ok=True)
    out = os.path.join(RAW, f"{site}_pool.csv")
    done = set(open(out + ".done").read().split()) if os.path.exists(out + ".done") else set()
    new_file = not os.path.exists(out)

    with open(out, "a", newline="") as fo, open(out + ".log", "a", newline="") as fl, open(out + ".done", "a") as fd:
        writer, log = csv.writer(fo), csv.writer(fl)
        if new_file:
            writer.writerow(["url", "date", "month", "sitemap"])

        robots = urllib.robotparser.RobotFileParser()
        robots_txt = fetch(base + "/robots.txt", args.delay, log)
        robots.parse((robots_txt or b"").decode("utf-8", "replace").splitlines())
        indexes = list(robots.site_maps() or [base + "/sitemap.xml"])

        # Read the sitemap indexes to find the child sitemaps we want.
        children, n_req = [], 1
        for idx in indexes:
            if not robots.can_fetch(USER_AGENT, idx):
                continue
            body = fetch(idx, args.delay, log)
            n_req += 1
            if body is None:
                continue
            try:
                entries = list(parse_sitemap(body))
            except ET.ParseError:
                continue
            kids = [loc for kind, loc, _ in entries if kind == "index" and wanted_child(site, loc, args)]
            print(f"[{n_req} req] {idx} -> {len(kids)} wanted child sitemaps")
            children += kids
        children = list(dict.fromkeys(children))
        if site == "fox":
            children.sort(key=fox_page)  # newest first; stop once a whole page is older than --start
        else:
            children.sort()
        months = sorted({m for m in map(month_of, children) if m})
        if months:
            print(f"NBC monthly sitemaps found: {months[0]} .. {months[-1]} ({len(months)} months)")

        n_links = 0
        for loc in children:
            if n_req >= args.max_requests:
                print(f"stopped at --max-requests {args.max_requests}")
                break
            if loc in done or not robots.can_fetch(USER_AGENT, loc):
                continue
            if site == "fox" and args.max_page and fox_page(loc) > args.max_page:
                continue
            body = fetch(loc, args.delay, log)
            n_req += 1
            if body is None:
                print(f"[{n_req} req] {loc} -> request failed, see log")
                continue
            try:
                entries = [(u, d) for kind, u, d in parse_sitemap(body) if kind == "url"]
            except ET.ParseError:
                print(f"[{n_req} req] {loc} -> not XML, skipped")
                continue
            kept, why, page_months = 0, Counter(), []
            for url, lastmod in entries:
                # NBC: month from the sitemap name; Fox: month from <lastmod>.
                month = month_of(loc) if site == "nbc" else month_of(lastmod)
                if month:
                    page_months.append(month)
                path = urlparse(url).path
                if host not in urlparse(url).netloc:
                    why["other site"] += 1
                elif SKIP_PATH.search(path) or not headline_text(url):
                    why["no headline / listing"] += 1
                elif not month or not (args.start <= month <= args.end):
                    why["date out of range"] += 1
                else:
                    writer.writerow([url, lastmod, month, loc])
                    kept += 1
            n_links += kept
            fd.write(loc + "\n")
            fo.flush()
            fd.flush()
            span = f"{min(page_months)}..{max(page_months)}" if page_months else "no dates"
            print(f"[{n_req} req] {loc} -> {len(entries)} links ({span}), kept {kept} | total {n_links}"
                  + (" | skipped: " + ", ".join(f"{k} {v}" for k, v in why.most_common()) if why else ""))
            if site == "fox" and page_months and max(page_months) < args.start:
                print(f"Fox page {fox_page(loc)} is entirely before {args.start}; older pages not needed.")
                break
    print(f"\ndone: {n_links} links in {n_req} requests -> {out}")


# ---------------------------------------------------------------- step 2: build

def read_rows(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build(args):
    rng = random.Random(args.seed)
    pools = {}
    for site in SITES:
        path = os.path.join(RAW, f"{site}_pool.csv")
        if not os.path.exists(path):
            raise SystemExit(f"missing {path}: run 'collect --site {site}' first")
        pools[site] = read_rows(path)

    # Clean headline + de-duplicate. A headline seen on BOTH sites is dropped (ambiguous label).
    by_head = defaultdict(set)
    for site, rows in pools.items():
        for r in rows:
            r["headline"] = headline_text(r["url"])
            by_head[r["headline"]].add(site)
    cand = defaultdict(list)  # (site, month) -> rows
    stats = Counter()
    for site, rows in pools.items():
        seen = set()
        for r in rows:
            h = r["headline"]
            if len(h.split()) < args.min_words:
                stats[f"{site} too short"] += 1
            elif len(by_head[h]) > 1:
                stats[f"{site} headline on both sites"] += 1
            elif h in seen:
                stats[f"{site} duplicate headline"] += 1
            elif args.start <= r["month"] <= args.end:
                seen.add(h)
                cand[(site, r["month"])].append(r)
    if stats:
        print("dropped: " + ", ".join(f"{k} {v}" for k, v in sorted(stats.items())))

    # Optional flag: is this URL / headline already in the old training data? (read only)
    old_urls, old_heads = set(), set()
    for path in args.old:
        if os.path.exists(path):
            for r in read_rows(path):
                if r.get("url"):
                    old_urls.add(r["url"])
                    old_heads.add(headline_text(r["url"]))
        else:
            print(f"(--old file not found, ignored: {path})")

    # Equal quota per month for both sites, so year AND month mix are the same for Fox and NBC.
    per_month = args.per_year // 12
    years = range(int(args.start[:4]), int(args.end[:4]) + 1)
    out_rows, table, short = [], defaultdict(Counter), []
    for site in SITES:
        for y in years:
            for m in range(1, 13):
                key = f"{y}-{m:02d}"
                if not (args.start <= key <= args.end):
                    continue
                rows = cand.get((site, key), [])
                take = rng.sample(rows, min(per_month, len(rows)))
                if len(rows) < per_month:
                    short.append(f"{site} {key}: {len(rows)}/{per_month}")
                for r in take:
                    out_rows.append({
                        "url": r["url"], "source": site, "label": 1 if site == "nbc" else 0,
                        "year": y, "month": key, "date": r["date"], "section": section(r["url"]),
                        "headline": r["headline"],
                        "in_old_data": int(r["url"] in old_urls or r["headline"] in old_heads),
                    })
                    table[y][site] += 1
    if not out_rows:
        raise SystemExit("no rows selected: check --start/--end and the pools")
    rng.shuffle(out_rows)
    out = os.path.join(HERE, args.out)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    print(f"\n{len(out_rows)} rows -> {out}  (label: fox=0, nbc=1; {per_month} per site per month)")
    print(f"{'year':>6} {'fox':>7} {'nbc':>7}")
    for y in years:
        print(f"{y:>6} {table[y]['fox']:>7} {table[y]['nbc']:>7}")
    if short:
        print(f"\n{len(short)} months had fewer links than the quota: " + "; ".join(short[:20])
              + (" ..." if len(short) > 20 else ""))
    if old_urls:
        print(f"rows already in old data (in_old_data=1): {sum(r['in_old_data'] for r in out_rows)}")


# ---------------------------------------------------------------- step 3: verify

PUBLISHED = [re.compile(p) for p in (
    r'"datePublished"\s*:\s*"([^"]+)"',
    r'property="article:published_time"\s+content="([^"]+)"',
    r'content="([^"]+)"\s+property="article:published_time"',
    r'name="dc.date"\s+content="([^"]+)"',
)]


def verify(args):
    rng = random.Random(args.seed)
    rows = read_rows(os.path.join(HERE, args.data))
    out = os.path.join(HERE, "drift_verify.csv")
    with open(out, "w", newline="") as fo, open(out + ".log", "a", newline="") as fl:
        w, log = csv.writer(fo), csv.writer(fl)
        w.writerow(["url", "source", "sitemap_month", "published", "published_month", "same_year", "same_month"])
        robots = {}
        for site, base in SITES.items():
            rp = urllib.robotparser.RobotFileParser()
            rp.parse(((fetch(base + "/robots.txt", args.delay, log) or b"").decode("utf-8", "replace")).splitlines())
            robots[site] = rp
        for site in SITES:
            sample = [r for r in rows if r["source"] == site]
            sample = rng.sample(sample, min(args.n, len(sample)))
            same_y = same_m = got = 0
            for r in sample:
                if not robots[site].can_fetch(USER_AGENT, r["url"]):
                    continue
                body = fetch(r["url"], args.delay, log, retries=2)
                text = (body or b"").decode("utf-8", "replace")
                pub = next((m.group(1) for p in PUBLISHED for m in [p.search(text)] if m), "")
                pm = month_of(pub)
                sy, sm = int(bool(pm) and pm[:4] == r["month"][:4]), int(pm == r["month"])
                if pm:
                    got, same_y, same_m = got + 1, same_y + sy, same_m + sm
                w.writerow([r["url"], site, r["month"], pub, pm or "", sy, sm])
                fo.flush()
            print(f"{site}: found a publish date on {got}/{len(sample)} pages; "
                  f"same year {same_y}/{got}, same month {same_m}/{got}")
    print(f"details -> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="read sitemaps, save all dated links")
    c.add_argument("--site", choices=SITES, required=True)
    c.add_argument("--start", default="2018-01", help="first month, YYYY-MM")
    c.add_argument("--end", default="2025-12", help="last month, YYYY-MM")
    c.add_argument("--delay", type=float, default=2.0, help="seconds between requests (+ up to 50%% jitter)")
    c.add_argument("--max-requests", type=int, default=400)
    c.add_argument("--max-page", type=int, default=None, help="Fox: never read article pages above N")
    c.add_argument("--nbc-video", action="store_true", help="also read NBC monthly video sitemaps")

    b = sub.add_parser("build", help="sample a balanced year x source dataset from the pools")
    b.add_argument("--start", default="2018-01")
    b.add_argument("--end", default="2025-12")
    b.add_argument("--per-year", type=int, default=1500, help="links per site per year (split evenly by month)")
    b.add_argument("--min-words", type=int, default=3, help="drop cleaned headlines shorter than this")
    b.add_argument("--old", nargs="*", default=[], help="old csv files (url column) for the in_old_data flag")
    b.add_argument("--out", default="drift_dataset.csv")
    b.add_argument("--seed", type=int, default=0)

    v = sub.add_parser("verify", help="compare sitemap dates with article datePublished on a sample")
    v.add_argument("--data", default="drift_dataset.csv")
    v.add_argument("--n", type=int, default=50, help="articles per site")
    v.add_argument("--delay", type=float, default=3.0)
    v.add_argument("--seed", type=int, default=0)

    args = p.parse_args()
    {"collect": collect, "build": build, "verify": verify}[args.cmd](args)


if __name__ == "__main__":
    main()
