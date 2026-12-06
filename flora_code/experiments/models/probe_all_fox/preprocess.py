"""Project B preprocessing.

prepare_data(csv_path) -> (X, y)
  X: list[str]  one normalized link path per CSV row, same order, no rows dropped
  y: list[str]  "FoxNews" / "NBC" when the link still has its website name, else []
"""
from __future__ import annotations

import csv
from typing import List, Tuple
from urllib.parse import urlparse

URL_COLUMNS = ("url", "link", "path")


def _label_from_host(host: str) -> str | None:
    host = host.lower()
    if "foxnews" in host:
        return "FoxNews"
    if "nbcnews" in host:
        return "NBC"
    return None


def normalize_link(raw: str) -> Tuple[str, str | None]:
    """Strip the website name so training inputs look like test inputs.

    Returns (path_text, label_or_None).
    "https://www.foxnews.com/politics/x"  -> ("/politics/x", "FoxNews")
    "/politics/x"                          -> ("/politics/x", None)
    """
    s = (raw or "").strip()
    parsed = urlparse(s)
    label = None
    if parsed.netloc:
        label = _label_from_host(parsed.netloc)
        path = (parsed.path or "/") + ("?" + parsed.query if parsed.query else "")
    else:
        path = s
    path = path.lower()
    if not path.startswith("/"):
        path = "/" + path
    return path, label


def _read_links(csv_path: str) -> List[str]:
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        return []
    header = [h.strip().lower() for h in rows[0]]
    col = 0
    has_header = False
    for name in URL_COLUMNS:
        if name in header:
            col, has_header = header.index(name), True
            break
    body = rows[1:] if has_header else rows
    # one input per row, even if a row is empty or malformed
    return [(r[col] if len(r) > col else "") for r in body]


def prepare_data(csv_path: str):
    links = _read_links(csv_path)
    X, labels = [], []
    for raw in links:
        path, label = normalize_link(raw)
        X.append(path)
        labels.append(label)
    y = labels if all(l is not None for l in labels) and labels else []
    return X, y
