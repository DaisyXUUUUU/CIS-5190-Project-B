"""Project B preprocessing (v5): headline words only, matching the leaderboard input.

prepare_data(csv_path) -> (X, y)
  X: list[str]  one lower-cased headline per CSV row, same order, nothing dropped
  y: list[str]  "FoxNews"/"NBC" when a row still has its website name, else ""

Works whether a row is a full URL, a path (/politics/some-headline), a bare slug
(some-headline) or plain text (some headline): only the last path segment is kept,
split on - and _, and every word containing a digit (article IDs, years) is removed.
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


def label_of(raw: str) -> str:
    host = urlparse((raw or "").strip()).netloc.lower()
    if "foxnews" in host:
        return "FoxNews"
    if "nbcnews" in host:
        return "NBC"
    return ""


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


def prepare_data(csv_path: str) -> Tuple[List[str], List[str]]:
    raw = _read_rows(csv_path)
    return [headline_text(r) for r in raw], [label_of(r) for r in raw]
