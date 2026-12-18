"""Full refresh: python -m boxoffice.ingest [--years 2002-2026] [--pull-date YYYY-MM-DD]

Writes:
    data/interim/bom_releases.parquet     every wide release, before cleaning
    data/interim/tmdb_movies.parquet      TMDB fields per film
    data/interim/tmdb_collections.parquet collection parts (franchise history)
    data/interim/wiki_views.parquet       daily page views, days 120 to 1 before release
    data/processed/films.parquet          one row per film, cleaned
    reports/distributor_changes.md        v1 against v2 distributor
"""

from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from .. import clean
from . import bom, cpi, tmdb, wiki

V1_CSV = Path("v1/box_office_dataset_1990-2025_revised.csv")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Full data refresh")
    p.add_argument("--years", default=f"2002-{datetime.now().year}")
    p.add_argument("--pull-date", default=date.today().isoformat())
    p.add_argument("--raw-root", default="data/raw")
    p.add_argument("--skip-wiki", action="store_true")
    a = p.parse_args(argv)
    interim, processed = Path("data/interim"), Path("data/processed")
    interim.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        print(msg, flush=True)

    releases = bom.build(bom._parse_years(a.years), raw_root=a.raw_root, pull_date=a.pull_date, log=log)
    releases.to_parquet(interim / "bom_releases.parquet", index=False)
    log(f"Box Office Mojo: {len(releases)} wide releases")

    ids = releases.loc[releases["is_original_release"].fillna(False).astype(bool), "imdb_id"].dropna()
    movies, parts = tmdb.build(sorted(set(ids)), raw_root=a.raw_root, pull_date=a.pull_date, log=log)
    movies.to_parquet(interim / "tmdb_movies.parquet", index=False)
    parts.to_parquet(interim / "tmdb_collections.parquet", index=False)

    prices = cpi.load(raw_root=a.raw_root, pull_date=a.pull_date)
    films = clean.build_films(releases, movies, prices, a.pull_date)
    films.to_parquet(processed / "films.parquet", index=False)
    log(f"films.parquet: {len(films)} films, {int(films['target_dom_7day'].notna().sum())} with a 7-day target")

    if not a.skip_wiki:
        views = wiki.build(films.assign(us_release_date=films["release_date"].dt.date.astype(str)),
                           raw_root=a.raw_root, pull_date=a.pull_date, log=log)
        views.to_parquet(interim / "wiki_views.parquet", index=False)

    if V1_CSV.exists():
        write_distributor_report(clean.distributor_changes(films, pd.read_csv(V1_CSV)))


def write_distributor_report(m: pd.DataFrame, path: Path = Path("reports/distributor_changes.md")) -> None:
    changed = m[m["changed"]]
    by_old = changed.groupby("v1_distributor").size().sort_values(ascending=False).head(30)
    by_new = changed.groupby("distributor").size().sort_values(ascending=False).head(30)
    lines = [
        "# Distributor changes, v1 to v2",
        "",
        "v1 used the first TMDB production company as the distributor. v2 uses the",
        "distributor Box Office Mojo records for the domestic release (fix F1).",
        "",
        f"Films in both datasets: {len(m)}. Distributor changed: {len(changed)} "
        f"({len(changed) / max(len(m), 1):.0%}).",
        "",
        "## Most common old values among changed films",
        "",
        "| v1 value | films |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in by_old.items()],
        "",
        "## Most common new values among changed films",
        "",
        "| v2 distributor | films |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in by_new.items()],
        "",
        "## Every changed film",
        "",
        "| Film | Release | v1 | v2 |",
        "|---|---|---|---|",
        *[
            f"| {r.title} | {pd.Timestamp(r.release_date).date()} | {r.v1_distributor} | {r.distributor} |"
            for r in changed.sort_values("release_date").itertuples()
        ],
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
