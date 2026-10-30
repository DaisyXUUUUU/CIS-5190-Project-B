"""Step 2: collect new Fox News / NBC News article links from the sites' XML sitemaps.

We only read sitemap XML files (lists of article URLs), never the article pages,
so the number of requests stays small. The script
  1. reads robots.txt, takes the 'Sitemap:' entries and respects Disallow rules,
  2. walks sitemap indexes breadth-first, skipping child sitemaps whose name or
     <lastmod> falls outside [--start, --end],
  3. waits --delay seconds (plus a little jitter) between ALL requests and backs
     off on errors / HTTP 429,
  4. appends every article URL to --out as it goes and logs each request to
     --out + '.log', so an interrupted run can be resumed by running it again.

Only the standard library is used.

Usage (run on your own computer). Try a few requests first to see the sitemap structure:
  python data/scrape.py --site fox --max-requests 5
Then the full runs:
  python data/scrape.py --site fox --start 2023-01 --end 2025-12 --max-urls 10000
  python data/scrape.py --site nbc --start 2023-01 --end 2025-12 --max-urls 10000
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
from collections import deque
from datetime import datetime, timezone
from urllib.parse import urlparse

SITES = {"fox": "https://www.foxnews.com", "nbc": "https://www.nbcnews.com"}
USER_AGENT = "Mozilla/5.0 (compatible; CIS5190-student-project; polite sitemap reader)"
# Paths that are listing / non-article pages; checked against the URL path.
SKIP_PATH = re.compile(r"/(category|tag|tags|person|author|authors|shows|topic|search|about|contact)(/|$)")
DATE_IN_NAME = re.compile(r"(20\d\d)[-_/]?(0[1-9]|1[0-2])")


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
    """Yields ('index'|'url', loc, lastmod) entries, ignoring XML namespaces."""
    root = ET.fromstring(body)
    kind = "index" if root.tag.endswith("sitemapindex") else "url"
    for node in root:
        loc = lastmod = ""
        for child in node:
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "loc":
                loc = (child.text or "").strip()
            elif tag == "lastmod":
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
    parser.add_argument("--out", default=None, help="default data/scraped/<site>_urls.csv")
    args = parser.parse_args()

    base = SITES[args.site]
    host = urlparse(base).netloc
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "scraped", f"{args.site}_urls.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    # Resume support: URLs already saved and sitemaps already read are skipped.
    seen_urls, done_maps = set(), set()
    if os.path.exists(out):
        with open(out) as f:
            seen_urls = {row["url"] for row in csv.DictReader(f)}
    if os.path.exists(out + ".log"):
        with open(out + ".log") as f:
            done_maps = {row[1] for row in csv.reader(f) if len(row) > 2 and row[2] == "200"}

    new_file = not os.path.exists(out)
    with open(out, "a", newline="") as fo, open(out + ".log", "a", newline="") as fl:
        writer, log = csv.writer(fo), csv.writer(fl)
        if new_file:
            writer.writerow(["url", "lastmod", "sitemap"])

        robots = urllib.robotparser.RobotFileParser()
        robots_txt = fetch(base + "/robots.txt", args.delay, log)
        robots.parse((robots_txt or b"").decode("utf-8", "replace").splitlines())
        queue = deque(robots.site_maps() or [base + "/sitemap.xml"])
        print(f"start sitemaps: {list(queue)}")

        n_requests, n_new = 0, 0
        while queue and n_new < args.max_urls and n_requests < args.max_requests:
            sitemap = queue.popleft()
            if sitemap in done_maps or not robots.can_fetch(USER_AGENT, sitemap):
                continue
            body = fetch(sitemap, args.delay, log)
            n_requests += 1
            done_maps.add(sitemap)
            if body is None:
                continue
            try:
                entries = list(parse_sitemap(body))
            except ET.ParseError:
                print(f"  not XML, skipped: {sitemap}")
                continue
            for kind, loc, lastmod in entries:
                if kind == "index":
                    if in_range(month_of(lastmod) or month_of(loc), args.start, args.end):
                        queue.append(loc)
                    continue
                parsed = urlparse(loc)
                if host not in parsed.netloc or SKIP_PATH.search(parsed.path) or loc in seen_urls:
                    continue
                if parsed.path.count("/") < 2 or not in_range(month_of(lastmod), args.start, args.end):
                    continue
                writer.writerow([loc, lastmod, sitemap])
                seen_urls.add(loc)
                n_new += 1
            fo.flush()
            print(f"[{n_requests} req] {sitemap} -> total new urls {n_new}, queue {len(queue)}")

    print(f"done: {n_new} new URLs in {n_requests} requests -> {out}")


if __name__ == "__main__":
    main()
