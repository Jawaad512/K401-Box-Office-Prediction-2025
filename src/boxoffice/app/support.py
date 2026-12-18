"""Data loading and forecasting helpers for the Streamlit app."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .. import features as F
from .. import model as M
from ..ingest import tmdb

LABELS = {
    "budget_log": "Budget", "budget_missing": "Budget unknown", "runtime": "Runtime",
    "is_english": "English language", "is_us_origin": "US production", "genre_count": "Number of genres",
    "release_month": "Release month", "release_week": "Week of the year", "is_holiday_window": "Holiday window",
    "is_summer": "Summer release", "release_dow_friday": "Friday opening",
    "franchise_entry": "Entry number in franchise", "franchise_prior_known": "Earlier entries with results",
    "parent_7day_log": "Previous entry's first week", "franchise_mean_7day_log": "Franchise average first week",
    "franchise_last_ratio_log": "Trend of last two entries", "parent_legs": "Previous entry's legs",
    "years_since_parent": "Years since previous entry", "dist_median_7day_log": "Distributor track record",
    "dist_film_count": "Distributor wide releases (3 yrs)", "dist_is_other": "Smaller distributor",
    "director_prior_films": "Director's earlier films", "director_median_7day_log": "Director's typical opening",
    "director_best_7day_log": "Director's best opening", "cast_prior_films": "Lead cast's earlier films",
    "cast_median_7day_log": "Lead cast's typical opening", "cast_best_7day_log": "Lead cast's best opening",
    "writer_prior_films": "Writers' earlier films", "market_trailing_365_log": "Market size, last 12 months",
    "market_trailing_365_vs_prior": "Market growth", "comp_wide_same_week": "Wide releases same week",
    "comp_budget_same_week_log": "Competing budgets same week", "comp_same_genre_same_week": "Same-genre rivals",
    "horizon_days": "Days before release", "wiki_views_log": "Wikipedia interest (30 days)",
    "wiki_views_trend": "Wikipedia interest trend", "wiki_days_observed": "Days of Wikipedia data",
}


def label(f: str) -> str:
    if f.startswith("genre_"):
        return "Genre: " + f[6:].replace("_", " ")
    if f.startswith("rating_"):
        return "Rated " + f[7:].replace("PG13", "PG-13")
    return LABELS.get(f, f)


@dataclass
class AppData:
    films: pd.DataFrame
    collections: pd.DataFrame | None
    wiki: pd.DataFrame | None
    bundles: dict
    backtest: dict
    distributors: list
    train_X: dict


def load_everything(root: Path) -> AppData:
    films = pd.read_parquet(root / "data" / "processed" / "films.parquet")
    films["release_date"] = pd.to_datetime(films["release_date"])
    coll_p = root / "data" / "interim" / "tmdb_collections.parquet"
    wiki_p = root / "data" / "interim" / "wiki_views.parquet"
    coll = pd.read_parquet(coll_p) if coll_p.exists() else None
    wiki = pd.read_parquet(wiki_p) if wiki_p.exists() else None
    bundles = {m: M.load_model(m, root / "models") for m in F.HORIZONS if (root / "models" / f"{m}.pkl").exists()}
    bt = {}
    for m in F.HORIZONS:
        p = root / "reports" / f"backtest_predictions_{m}.parquet"
        if p.exists():
            bt[m] = pd.read_parquet(p)
    recent = films[films["release_date"] >= films["release_date"].max() - pd.Timedelta(days=3 * 365)]
    counts = recent["distributor"].value_counts()
    dists = sorted(counts[counts >= F.MIN_LEVEL_FILMS].index) + ["Other"]
    train_X = {}
    for m in bundles:
        have = films.dropna(subset=[F.TARGET])
        X = F.build_features(have, history=films, horizon_days=F.HORIZONS[m],
                             wiki=wiki if m == "v2-late" else None, collections=coll)
        train_X[m] = X[bundles[m]["features"]]
    return AppData(films, coll, wiki, bundles, bt, dists, train_X)


def _ensure_key() -> None:
    if os.environ.get(tmdb.API_KEY_ENV):
        return
    try:
        import streamlit as st

        if tmdb.API_KEY_ENV in st.secrets:
            os.environ[tmdb.API_KEY_ENV] = st.secrets[tmdb.API_KEY_ENV]
    except Exception:
        pass


def search_tmdb(query: str) -> pd.DataFrame:
    _ensure_key()
    r = requests.get(f"{tmdb.BASE_URL}/search/movie",
                     params={"api_key": tmdb.get_api_key(), "query": query, "include_adult": "false"}, timeout=20)
    if r.status_code != 200:
        return pd.DataFrame()
    res = r.json().get("results", [])[:10]
    df = pd.DataFrame([{"id": x["id"], "label": f"{x['title']} ({(x.get('release_date') or '')[:4] or 'TBA'})"}
                       for x in res])
    return df


def film_from_tmdb(tmdb_id: int, d: AppData) -> dict:
    """A feature-ready row for any TMDB film, released or not."""
    known = d.films[d.films["tmdb_id"] == tmdb_id]
    if len(known):
        return known.iloc[0].to_dict()
    _ensure_key()
    client = tmdb.TMDBClient(raw_root=Path(os.environ.get("TMPDIR", "/tmp")) / "boxoffice_app")
    m = client.movie(tmdb_id)
    rec = tmdb.movie_record(m)
    rec["imdb_id"] = rec["imdb_id_tmdb"]
    rec["title"] = rec["tmdb_title"]
    rec["release_date"] = rec["us_theatrical_date_tmdb"] or rec["tmdb_release_date"]
    rec["production_budget_raw_adj"] = rec["budget_tmdb"] if (rec["budget_tmdb"] or 0) >= 100_000 else None
    rec["distributor"] = None
    if rec.get("collection_id") and (d.collections is None or rec["collection_id"] not in set(d.collections["collection_id"])):
        c = client.collection(rec["collection_id"]) or {}
        parts = pd.DataFrame([{"collection_id": rec["collection_id"], "tmdb_id": p["id"], "title": p.get("title"),
                               "release_date": p.get("release_date") or None} for p in c.get("parts", [])])
        d.collections = pd.concat([d.collections, parts], ignore_index=True) if d.collections is not None else parts
    return rec


def make_row(base: dict, release: date, distributor: str | None, budget: float | None) -> dict:
    row = dict(base)
    row["release_date"] = pd.Timestamp(release)
    row["distributor"] = distributor
    row["production_budget_raw_adj"] = budget
    return row


def _model_for(release: pd.Timestamp, as_of: pd.Timestamp, bundles: dict) -> tuple[str, str]:
    days = (release - as_of).days
    if days <= F.HORIZONS["v2-late"] and "v2-late" in bundles:
        return "v2-late", ""
    if days > F.HORIZONS["v2-early"]:
        return "v2-early", f"The forecast date is {days} days out; the earliest model is trained at 180."
    return ("v2-early" if "v2-early" in bundles else "v2-late"), ""


def forecast(row: dict, as_of: pd.Timestamp, d: AppData) -> dict:
    release = pd.Timestamp(row["release_date"])
    name, note = _model_for(release, as_of, d.bundles)
    bundle = d.bundles[name]
    one = pd.DataFrame([row])
    one[F.TARGET] = np.nan
    one["imdb_id"] = one.get("imdb_id", pd.Series([None])).fillna("tt_new")
    hist = d.films[d.films["imdb_id"] != one.at[0, "imdb_id"]]
    wiki = d.wiki if name == "v2-late" else None
    X = F.build_features(one, history=hist, as_of=as_of, wiki=wiki, collections=d.collections)[bundle["features"]]
    p = bundle["model"].predict(X).iloc[0]
    contrib = M.contributions(bundle, X).iloc[0].drop("_base")
    return {
        "model": name, "horizon": F.HORIZONS[name], "note": note,
        "q10": float(np.expm1(p["q10"])), "q50": float(np.expm1(p["q50"])), "q90": float(np.expm1(p["q90"])),
        "contrib": contrib, "similar": _similar(X, name, d, exclude=one.at[0, "imdb_id"]),
    }


def _similar(X: pd.DataFrame, name: str, d: AppData, exclude: str, k: int = 5) -> pd.DataFrame:
    T = d.train_X[name]
    cols = [c for c in T.columns if c not in ("horizon_days",)]
    mu, sd = T[cols].mean(), T[cols].std().replace(0, 1)
    Z = ((T[cols] - mu) / sd).fillna(0)
    z = ((X[cols] - mu) / sd).fillna(0).iloc[0]
    dist = np.sqrt(((Z - z) ** 2).sum(axis=1))
    films = d.films.loc[T.index]
    dist = dist[films["imdb_id"] != exclude]
    idx = dist.nsmallest(k).index
    f = d.films.loc[idx]
    return pd.DataFrame({"Film": f["title"], "Released": f["release_date"].dt.strftime("%b %Y"),
                         "Distributor": f["distributor"], "7-day gross": f[F.TARGET] / 1e6})
