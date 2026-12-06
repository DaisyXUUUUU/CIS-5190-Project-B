"""Project B preprocessing for model V5: headline words only, the same input the leaderboard gives.

prepare_data(csv_path) -> (X, y)
  X: list[str]  one lower-cased headline per CSV row, same order, no row dropped
  y: list[int]  1 = NBC, 0 = FoxNews, -1 when the row has no website name (e.g. the leaderboard input)

Any form works: full URL, path (/politics/some-headline), bare slug or plain text.
Only the last path segment is kept, it is split on - and _, and every word that
contains a digit (article IDs, years) is removed.
"""
from __future__ import annotations

import csv
import html
import re
from typing import List, Tuple
from urllib.parse import unquote, urlparse

_SPLIT = re.compile(r"[-_\s]+")


def headline_text(raw: str) -> str:
    s = (raw or "").strip()
    parsed = urlparse(s)
    path = parsed.path if parsed.netloc else s.split("?")[0].split("#")[0]
    segs = [x for x in path.split("/") if x]
    tail = segs[-1] if segs else ""
    tail = tail.rsplit(".", 1)[0] if tail.endswith((".html", ".htm")) else tail
    tail = unquote(html.unescape(tail)).lower()
    return " ".join(w for w in _SPLIT.split(tail) if w and not any(c.isdigit() for c in w))


def label_of(raw: str) -> int:
    host = urlparse((raw or "").strip()).netloc.lower()
    if "nbcnews" in host:
        return 1
    if "foxnews" in host:
        return 0
    return -1


def _read_rows(csv_path: str) -> List[str]:
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        return []
    header = [h.strip().lower() for h in rows[0]]
    if "url" in header:
        col = header.index("url")
        return [(r[col] if len(r) > col else "") for r in rows[1:]]
    return [(r[0] if r else "") for r in rows]


def prepare_data(csv_path: str) -> Tuple[List[str], List[int]]:
    raw = _read_rows(csv_path)
    return [headline_text(r) for r in raw], [label_of(r) for r in raw]
