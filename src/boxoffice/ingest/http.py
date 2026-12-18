"""Polite, cached HTTP fetching shared by the scrapers.

Every response body is written under ``data/raw/<source>/<pull date>/`` the
first time it is fetched, and read from there afterwards, so a build can be
repeated without fetching again.
"""

from __future__ import annotations

import hashlib
import random
import re
import time
from datetime import date
from pathlib import Path

import requests

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/140.0 Safari/537.36"
)
DEFAULT_RAW_ROOT = Path("data/raw")


class BlockedError(RuntimeError):
    """The site served a robot check. Stop rather than record empty data."""


class CachedFetcher:
    def __init__(
        self,
        source: str,
        raw_root: Path | str = DEFAULT_RAW_ROOT,
        pull_date: str | None = None,
        min_delay: float = 1.0,
        max_delay: float = 2.5,
        retries: int = 4,
    ):
        self.pull_date = pull_date or date.today().isoformat()
        self.dir = Path(raw_root) / source / self.pull_date
        self.dir.mkdir(parents=True, exist_ok=True)
        self.min_delay, self.max_delay, self.retries = min_delay, max_delay, retries
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"})
        self._last = 0.0

    def path_for(self, key: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", key).strip("_")
        if len(safe) > 120:
            safe = safe[:80] + "_" + hashlib.sha1(key.encode()).hexdigest()[:12]
        return self.dir / safe

    def get(self, url: str, key: str, params: dict | None = None) -> str | None:
        """Return the body for ``url``; None on a 400 or 404. Cached under ``key``."""
        path = self.path_for(key)
        if path.exists():
            return path.read_text(encoding="utf-8")
        for attempt in range(self.retries):
            wait = self._last + random.uniform(self.min_delay, self.max_delay) - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            try:
                r = self.session.get(url, params=params, timeout=30)
            except requests.RequestException:
                self._last = time.monotonic()
                time.sleep(2 ** (attempt + 1))
                continue
            self._last = time.monotonic()
            if r.status_code in (400, 404):  # e.g. a week 53 that the year does not have
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** (attempt + 2))
                continue
            r.raise_for_status()
            if "Robot Check" in r.text or "captcha" in r.text[:5000].lower():
                raise BlockedError(f"Robot check served for {url}")
            path.write_text(r.text, encoding="utf-8")
            return r.text
        raise RuntimeError(f"Gave up on {url} after {self.retries} attempts")
