"""English Wikipedia page views before the US release.

Articles are found from the IMDb ID through Wikidata (property P345). Daily
views come from the Wikimedia pageviews API, which starts in July 2015, so only
films released after January 2016 get a full 120-day window.

The article is looked up under its current title. Views recorded under an
earlier title before a page move are not included; this undercounts some films
whose article was renamed near release.
"""

from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

from .http import DEFAULT_RAW_ROOT

SPARQL = "https://query.wikidata.org/sparql"
PAGEVIEWS = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/"
    "all-access/user/{article}/daily/{start}/{end}"
)
# Wikimedia asks for a descriptive client name.
UA = "boxoffice-research/2.0 (python-requests; open-source film forecasting project)"
WINDOW_DAYS = 120
REQUEST_GAP = 0.5  # seconds between page-view requests
FIRST_AVAILABLE = date(2015, 7, 1)


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = UA
    return s


def resolve_articles(imdb_ids: list[str], batch: int = 200) -> dict[str, str]:
    """Map IMDb ID to English Wikipedia article title."""
    s = _session()
    out: dict[str, str] = {}
    ids = sorted(set(i for i in imdb_ids if i))
    for k in range(0, len(ids), batch):
        values = " ".join(f'"{i}"' for i in ids[k:k + batch])
        q = (
            "SELECT ?imdb ?article WHERE { VALUES ?imdb { " + values + " } "
            "?item wdt:P345 ?imdb . ?article schema:about ?item ; "
            "schema:isPartOf <https://en.wikipedia.org/> . }"
        )
        r = s.post(SPARQL, data={"query": q, "format": "json"}, timeout=90)
        r.raise_for_status()
        for b in r.json()["results"]["bindings"]:
            url = b["article"]["value"]
            out.setdefault(b["imdb"]["value"], url.rsplit("/wiki/", 1)[-1])
    return out


def daily_views(article: str, us_release: date, raw_dir: Path, session: requests.Session) -> pd.DataFrame:
    """Views for days 120 to 1 before ``us_release`` (cached as JSON)."""
    start = max(us_release - timedelta(days=WINDOW_DAYS), FIRST_AVAILABLE)
    end = us_release - timedelta(days=1)
    if end < start:
        return pd.DataFrame(columns=["date", "views"])
    cache = raw_dir / f"{quote(article, safe='')[:150]}_{us_release.isoformat()}.json"
    if cache.exists():
        items = json.loads(cache.read_text(encoding="utf-8"))
    else:
        url = PAGEVIEWS.format(article=quote(article, safe=""), start=start.strftime("%Y%m%d"),
                               end=end.strftime("%Y%m%d"))
        items = None
        for attempt in range(6):
            time.sleep(REQUEST_GAP)
            r = session.get(url, timeout=30)
            if r.status_code == 200:
                items = r.json().get("items", [])
                break
            if r.status_code == 404:  # no views recorded in the window
                items = []
                break
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(120, 5 * 2 ** attempt))
                continue
            raise RuntimeError(f"Pageviews API returned HTTP {r.status_code} for {article}")
        if items is None:
            raise RuntimeError("Pageviews API kept rate-limiting; stopping instead of recording gaps")
        cache.write_text(json.dumps(items), encoding="utf-8")
    return pd.DataFrame(
        {"date": [pd.Timestamp(i["timestamp"][:8]) for i in items], "views": [i["views"] for i in items]}
    )


def build(films: pd.DataFrame, raw_root: Path | str = DEFAULT_RAW_ROOT, pull_date: str | None = None,
          log=print) -> pd.DataFrame:
    """Long table: imdb_id, article, date, days_before, views.

    ``films`` needs imdb_id and us_release_date. Films released before 2016
    are skipped.
    """
    pull_date = pull_date or date.today().isoformat()
    raw_dir = Path(raw_root) / "wikipedia" / pull_date
    raw_dir.mkdir(parents=True, exist_ok=True)
    f = films.dropna(subset=["imdb_id", "us_release_date"])
    f = f[pd.to_datetime(f["us_release_date"]) >= "2016-01-01"]
    articles = resolve_articles(f["imdb_id"].tolist())
    log(f"Wikipedia: {len(articles)} of {len(f)} films have an English article")
    s = _session()
    frames = []
    for i, row in enumerate(f.itertuples(index=False), 1):
        art = articles.get(row.imdb_id)
        if not art:
            continue
        rel = date.fromisoformat(str(row.us_release_date)[:10])
        d = daily_views(art, rel, raw_dir, s)
        if d.empty:
            continue
        d["imdb_id"], d["article"] = row.imdb_id, art
        d["days_before"] = (pd.Timestamp(rel) - d["date"]).dt.days
        frames.append(d)
        if i % 250 == 0:
            log(f"  {i}/{len(f)} page-view series")
    cols = ["imdb_id", "article", "date", "days_before", "views"]
    return pd.concat(frames, ignore_index=True)[cols] if frames else pd.DataFrame(columns=cols)
