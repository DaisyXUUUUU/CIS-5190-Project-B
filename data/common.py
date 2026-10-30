"""Shared helpers for the data pipeline.

The headline cleaning rule is imported from tfidf_lr/preprocess.py so that training
data, scraped data and the leaderboard input all go through exactly the same code.
"""
from __future__ import annotations

import os
import sys
from urllib.parse import urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tfidf_lr"))

from preprocess import _label_from_host, _slug_to_text  # noqa: E402


def clean_headline(url: str) -> str:
    """Headline words only: last path segment, no site, no section, no digit words."""
    return _slug_to_text(urlparse(url).path)


def label_of(url: str) -> str:
    return _label_from_host(urlparse(url).netloc)


def section_of(url: str) -> str:
    """First path segment (e.g. 'politics'). Only for analysis, never a model feature."""
    parts = [p for p in urlparse(url).path.split("/") if p]
    return parts[0] if len(parts) > 1 else ""


def is_video(url: str) -> bool:
    return "/video/" in urlparse(url).path
