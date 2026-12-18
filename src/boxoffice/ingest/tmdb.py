"""TMDB client: details, credits, collection, keywords and US release dates."""

from __future__ import annotations

import json
import os
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from .http import DEFAULT_RAW_ROOT

API_KEY_ENV = "TMDB_API_KEY"
BASE_URL = "https://api.themoviedb.org/3"


def get_api_key() -> str:
    """Return the TMDB API key from the environment.

    The key is never written in code, notebooks or committed files. Set it in
    your shell or in a local ``.env`` file, which git ignores.
    """
    key = os.environ.get(API_KEY_ENV, "").strip() or _read_dotenv().get(API_KEY_ENV, "").strip()
    if not key and os.name == "nt":
        key = _read_windows_user_env(API_KEY_ENV)
    if not key:
        raise RuntimeError(
            f"{API_KEY_ENV} is not set. Create a key at "
            "https://www.themoviedb.org/settings/api and export it as "
            f"{API_KEY_ENV} before running ingestion."
        )
    return key


def _read_dotenv(path: Path | str = ".env") -> dict[str, str]:
    """Minimal KEY=value reader for a local, git-ignored .env file."""
    p = Path(path)
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            out[k.strip()] = v.strip().strip("'\"")
    return out


def _read_windows_user_env(name: str) -> str:
    """A user variable set after this shell started is only in the registry."""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            return str(winreg.QueryValueEx(k, name)[0]).strip()
    except OSError:
        return ""


# ----------------------------------------------------------------- fetching

APPEND = "credits,keywords,release_dates,external_ids"
US_THEATRICAL_TYPES = (3, 2)  # theatrical, then limited theatrical


class TMDBClient:
    """Cached TMDB v3 client. Responses go to data/raw/tmdb/<pull date>/.

    The key is sent as a query parameter but never written to disk or into an
    error message.
    """

    def __init__(self, raw_root: Path | str = DEFAULT_RAW_ROOT, pull_date: str | None = None,
                 delay: float = 0.05):
        self.pull_date = pull_date or date.today().isoformat()
        self.dir = Path(raw_root) / "tmdb" / self.pull_date
        self.dir.mkdir(parents=True, exist_ok=True)
        self._key = get_api_key()
        self.session = requests.Session()
        self.delay = delay

    def get(self, path: str, cache_key: str, **params) -> dict | None:
        file = self.dir / f"{cache_key}.json"
        if file.exists():
            data = json.loads(file.read_text(encoding="utf-8"))
            return None if data == {"_status": 404} else data
        err = "no attempt"
        for attempt in range(5):
            time.sleep(self.delay)
            try:
                r = self.session.get(f"{BASE_URL}{path}", params={"api_key": self._key, **params}, timeout=30)
            except requests.RequestException as e:
                err = type(e).__name__
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 404:
                file.write_text(json.dumps({"_status": 404}), encoding="utf-8")
                return None
            if r.status_code == 429 or r.status_code >= 500:
                err = f"HTTP {r.status_code}"
                time.sleep(2 ** (attempt + 1))
                continue
            if r.status_code != 200:
                raise RuntimeError(f"TMDB {path} returned HTTP {r.status_code}")
            file.write_text(r.text, encoding="utf-8")
            return r.json()
        raise RuntimeError(f"TMDB {path} failed after retries ({err})")

    def find_by_imdb(self, imdb_id: str) -> int | None:
        data = self.get(f"/find/{imdb_id}", f"find_{imdb_id}", external_source="imdb_id")
        hits = (data or {}).get("movie_results") or []
        return hits[0]["id"] if hits else None

    def movie(self, tmdb_id: int) -> dict | None:
        return self.get(f"/movie/{tmdb_id}", f"movie_{tmdb_id}", append_to_response=APPEND)

    def collection(self, collection_id: int) -> dict | None:
        return self.get(f"/collection/{collection_id}", f"collection_{collection_id}")


def us_release(movie: dict) -> tuple[str | None, str | None]:
    """US theatrical date and certification from the release_dates block."""
    for country in (movie.get("release_dates") or {}).get("results", []):
        if country.get("iso_3166_1") != "US":
            continue
        dates = country.get("release_dates", [])
        for kind in US_THEATRICAL_TYPES:
            picked = sorted((d for d in dates if d.get("type") == kind), key=lambda d: d["release_date"])
            if picked:
                cert = next((d["certification"] for d in picked if d.get("certification")), None)
                if cert is None:
                    cert = next((d["certification"] for d in dates if d.get("certification")), None)
                return picked[0]["release_date"][:10], cert
    return None, None


def movie_record(m: dict) -> dict:
    """Flatten one TMDB movie into the fields the feature builder needs."""
    credits = m.get("credits") or {}
    crew = credits.get("crew", [])
    cast = sorted(credits.get("cast", []), key=lambda c: c.get("order", 999))
    us_date, cert = us_release(m)
    coll = m.get("belongs_to_collection") or {}
    return {
        "tmdb_id": m["id"],
        "imdb_id_tmdb": m.get("imdb_id"),
        "tmdb_title": m.get("title"),
        "original_language": m.get("original_language"),
        "origin_country": "|".join(m.get("origin_country") or []),
        "tmdb_release_date": m.get("release_date") or None,
        "us_theatrical_date_tmdb": us_date,
        "mpaa_rating": cert or None,
        "budget_tmdb": m.get("budget") or None,
        "runtime": m.get("runtime") or None,
        "genres": "|".join(g["name"] for g in m.get("genres", [])),
        "collection_id": coll.get("id"),
        "collection_name": coll.get("name"),
        "production_companies": "|".join(c["name"] for c in m.get("production_companies", [])),
        "director_ids": "|".join(str(c["id"]) for c in crew if c.get("job") == "Director"),
        "writer_ids": "|".join(str(c["id"]) for c in crew if c.get("department") == "Writing"),
        "producer_ids": "|".join(str(c["id"]) for c in crew if c.get("job") == "Producer"),
        "cast_ids": "|".join(str(c["id"]) for c in cast[:5]),
        "keywords": "|".join(k["name"] for k in (m.get("keywords") or {}).get("keywords", [])),
        "overview": m.get("overview"),
    }


def build(imdb_ids: list[str], raw_root: Path | str = DEFAULT_RAW_ROOT, pull_date: str | None = None,
          log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (movies, collection parts) for the given IMDb IDs."""
    client = TMDBClient(raw_root=raw_root, pull_date=pull_date)
    rows, missing, collections = [], [], set()
    for i, imdb_id in enumerate(imdb_ids, 1):
        tid = client.find_by_imdb(imdb_id)
        m = client.movie(tid) if tid else None
        if m is None:
            missing.append(imdb_id)
            continue
        rec = movie_record(m)
        rec["imdb_id"] = imdb_id
        rows.append(rec)
        if rec["collection_id"]:
            collections.add(rec["collection_id"])
        if i % 250 == 0:
            log(f"  {i}/{len(imdb_ids)} TMDB films")
    parts = []
    for cid in sorted(collections):
        c = client.collection(cid) or {}
        for p in c.get("parts", []):
            parts.append({"collection_id": cid, "tmdb_id": p["id"], "title": p.get("title"),
                          "release_date": p.get("release_date") or None})
    log(f"TMDB: {len(rows)} films, {len(missing)} without a match, {len(collections)} collections")
    return pd.DataFrame(rows), pd.DataFrame(parts)
