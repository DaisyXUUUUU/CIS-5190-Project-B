"""Step 2: collect new Fox News / NBC News article links from the sites' XML sitemaps.

We only read sitemap XML files (lists of article URLs), never the article pages,
so the number of requests stays small. The script
  1. reads robots.txt, takes the 'Sitemap:' entries and respects Disallow rules,
  2. walks sitemap indexes in random order (so links come from many time
     periods), skipping video sitemaps and child sitemaps whose name has a date
     outside [--start, --end], and keeps at most --per-sitemap links from each,
  3. waits --delay seconds (plus a little jitter) between ALL requests and backs
     off on errors / HTTP 429,
  4. drops links whose headline is empty after the leaderboard cleaning rule
     (e.g. Fox video links like /video/6312345678) or whose date is out of range,
  5. appends every article URL to --out as it goes and logs each request to
     --out + '.log'; finished sitemaps go to --out + '.done', so an interrupted
     run can be resumed by running the same command again.

Only the standard library is used.

Usage (run on your own computer). Try a few requests first to see the sitemap structure:
  python3 scrape.py --site fox --max-requests 5
Then the full runs (defaults: 2023-01..2025-12, up to 10000 links per site):
  python3 scrape.py --site fox
  python3 scrape.py --site nbc
"""
from __future__ import annotations

import argparse
import csv
import gzip
import os
import random
import re
import time
import urllib.error
import urllib.request
import urllib.robotparser
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from urllib.parse import urlparse

SITES = {"fox": "https://www.foxnews.com", "nbc": "https://www.nbcnews.com"}
# Per-site defaults, found in the first runs on 2026-10-30. Fox article sitemaps are
# '?type=articles&page=N' with 5000 links each, newest first (page 11 was 2025-08,
# page 26 was 2024-02), so 2023-2025 is within pages 1-50 and needs ~40 of them.
# NBC has one sitemap per month and type (sitemap-2024-10-article.xml, ...-video...).
SITE_DEFAULTS = {"fox": {"max_page": 50, "per_sitemap": 250}, "nbc": {"max_page": None, "per_sitemap": 200}}
USER_AGENT = "Mozilla/5.0 (compatible; CIS5190-student-project; polite sitemap reader)"
# Paths that are listing / non-article pages; checked against the URL path.
SKIP_PATH = re.compile(r"/(category|tag|tags|person|author|authors|shows|topic|search|about|contact)(/|$)")
DATE_IN_NAME = re.compile(r"(20\d\d)[-_/]?(0[1-9]|1[0-2])")
DATE_TAGS = ("lastmod", "publication_date")


def page_ok(sitemap: str, max_page: int | None) -> bool:
    """False for '...?page=N' sitemaps with N > max_page (Fox pages are newest first)."""
    m = re.search(r"[?&]page=(\d+)", sitemap)
    return max_page is None or m is None or int(m.group(1)) <= max_page


def has_headline(path: str) -> bool:
    """Same idea as the leaderboard rule: last segment must keep a word without digits."""
    parts = [p for p in path.split("/") if p]
    words = parts[-1].replace("_", "-").split("-") if parts else []
    return any(w and not any(c.isdigit() for c in w) for w in words)


def fetch(url: str, delay: float, log: csv.writer, retries: int = 4) -> bytes | None:
    for attempt in range(retries):
        time.sleep(delay + random.uniform(0, delay / 2))
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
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


def month_of(text: str) -> str | None:
    """'YYYY-MM' from a lastmod value or a sitemap file name, if present."""
    m = DATE_IN_NAME.search(text or "")
    return f"{m.group(1)}-{m.group(2)}" if m else None


def in_range(month: str | None, start: str, end: str) -> bool:
    return month is None or start <= month <= end


def parse_sitemap(body: bytes):
    """Yields ('index'|'url', loc, date) entries, ignoring XML namespaces.
    date is <lastmod>, or <news:publication_date> for news sitemaps."""
    root = ET.fromstring(body)
    kind = "index" if root.tag.endswith("sitemapindex") else "url"
    for node in root:
        loc = lastmod = ""
        for child in node.iter():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "loc" and not loc:
                loc = (child.text or "").strip()
            elif tag in DATE_TAGS and not lastmod:
                lastmod = (child.text or "").strip()
        if loc:
            yield kind, loc, lastmod


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", choices=SITES, required=True)
    parser.add_argument("--start", default="2023-01", help="first month to keep, YYYY-MM")
    parser.add_argument("--end", default="2025-12", help="last month to keep, YYYY-MM")
    parser.add_argument("--delay", type=float, default=1.5, help="seconds between requests")
    parser.add_argument("--max-urls", type=int, default=10000)
    parser.add_argument("--max-requests", type=int, default=2000)
    parser.add_argument("--per-sitemap", type=int, default=None, help="max links kept from one sitemap (site default)")
    parser.add_argument("--max-page", type=int, default=None, help="skip '?page=N' sitemaps with N above this (site default)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="default scraped/<site>_urls.csv next to this script")
    args = parser.parse_args()
    for key, value in SITE_DEFAULTS[args.site].items():
        if getattr(args, key) is None:
            setattr(args, key, value)

    base = SITES[args.site]
    host = urlparse(base).netloc
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "scraped", f"{args.site}_urls.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    # Resume support: URLs already saved and link sitemaps already read are skipped.
    # Index sitemaps are always read again, since they lead to the unfinished ones.
    seen_urls, done_maps = set(), set()
    if os.path.exists(out):
        with open(out) as f:
            seen_urls = {row["url"] for row in csv.DictReader(f)}
    if os.path.exists(out + ".done"):
        with open(out + ".done") as f:
            done_maps = set(f.read().split())
    rng = random.Random(args.seed)

    new_file = not os.path.exists(out)
    with open(out, "a", newline="") as fo, open(out + ".log", "a", newline="") as fl, open(out + ".done", "a") as fd:
        writer, log = csv.writer(fo), csv.writer(fl)
        if new_file:
            writer.writerow(["url", "lastmod", "sitemap"])

        robots = urllib.robotparser.RobotFileParser()
        robots_txt = fetch(base + "/robots.txt", args.delay, log)
        robots.parse((robots_txt or b"").decode("utf-8", "replace").splitlines())
        queue = list(robots.site_maps() or [base + "/sitemap.xml"])
        print(f"start sitemaps: {list(queue)}")

        n_requests, n_new = 0, 0
        while queue and n_new < args.max_urls and n_requests < args.max_requests:
            # Random order mixes the sitemaps listed in robots.txt with the ones from indexes.
            sitemap = queue.pop(rng.randrange(len(queue)))
            if sitemap in done_maps or not robots.can_fetch(USER_AGENT, sitemap):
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
            # A child's <lastmod> is when it last changed, not how old its links are,
            # so only a date in its name is used to skip it. Fox video sitemaps only hold
            # /video/<id> links with no headline words; NBC video links do have them.
            children = [loc for kind, loc, _ in entries if kind == "index"]
            queue.extend(
                c for c in children
                if in_range(month_of(c), args.start, args.end) and not (args.site == "fox" and "video" in c) and page_ok(c, args.max_page)
            )
            candidates, why, months = [], Counter(), []
            for kind, loc, lastmod in entries:
                if kind == "index":
                    continue
                parsed = urlparse(loc)
                month = month_of(lastmod)
                if month:
                    months.append(month)
                if host not in parsed.netloc:
                    why["other site"] += 1
                elif SKIP_PATH.search(parsed.path):
                    why["listing page"] += 1
                elif loc in seen_urls:
                    why["already saved"] += 1
                elif not has_headline(parsed.path):
                    why["no headline"] += 1
                elif not in_range(month, args.start, args.end):
                    why["date out of range"] += 1
                else:
                    candidates.append((loc, lastmod))
            # Random sample, so the kept links cover the sitemap's whole date range.
            if len(candidates) > args.per_sitemap:
                why["over --per-sitemap"] += len(candidates) - args.per_sitemap
                candidates = rng.sample(candidates, args.per_sitemap)
            for loc, lastmod in candidates:
                writer.writerow([loc, lastmod, sitemap])
                seen_urls.add(loc)
            kept = len(candidates)
            n_new += kept
            if not children:
                fd.write(sitemap + "\n")
                done_maps.add(sitemap)
            fo.flush()
            fd.flush()
            info = f"{len(children)} sitemaps listed" if children else f"{len(entries)} links, kept {kept}"
            if months:
                info += f", dates {min(months)}..{max(months)}"
            if why:
                info += " | skipped: " + ", ".join(f"{k} {v}" for k, v in why.most_common())
            print(f"[{n_requests} req] {sitemap} -> {info} | total {n_new}, queue {len(queue)}")

    print(f"done: {n_new} new URLs in {n_requests} requests -> {out}")
    with open(out) as f:
        rows = list(csv.DictReader(f))
    sections = Counter(([p for p in urlparse(r["url"]).path.split("/") if p] or [""])[0] for r in rows)
    print(f"\n{len(rows)} URLs in file. Top sections: " + ", ".join(f"{k}({v})" for k, v in sections.most_common(10)))
    print("random examples:")
    for r in rng.sample(rows, min(8, len(rows))):
        print(f"  {r['lastmod'][:10]:<10}  {r['url']}")


if __name__ == "__main__":
    main()
