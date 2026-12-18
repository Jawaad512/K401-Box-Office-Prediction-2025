"""Cleaning rules applied to the raw film table.

Every assignment uses an explicit ``.loc`` so the code behaves the same under
pandas 2 and pandas 3 (copy-on-write). v1 relied on chained assignment and
silently did nothing on pandas 3 (fix P5).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_CREDIBLE_BUDGET = 100_000


def clean_budget(films: pd.DataFrame, column: str = "production_budget_raw") -> pd.DataFrame:
    """Treat budgets under $100,000 as missing and flag every missing budget.

    v1 kept values such as $5 and $93 on studio films (fix P4). Gaps are filled
    from a second source later, in ingestion, not imputed here.
    """
    out = films.copy()
    out[column] = pd.to_numeric(out[column], errors="coerce").astype("float64")
    too_small = out[column] < MIN_CREDIBLE_BUDGET
    out.loc[too_small, column] = np.nan
    out["budget_missing"] = out[column].isna()
    return out


DATE_TOLERANCE_DAYS = 7
TARGET_EMBARGO_DAYS = 7


def build_films(bom: pd.DataFrame, tmdb: pd.DataFrame, cpi: pd.Series, pull_date: str) -> pd.DataFrame:
    """Join box office and TMDB into one row per film.

    Box Office Mojo is the source for the US release date and the distributor
    (fixes D1, F1). TMDB's values are kept beside them as tmdb_release_date
    and production_company.
    """
    from .ingest.cpi import to_constant_dollars

    b = bom.loc[bom["is_original_release"].fillna(False).astype(bool)].copy()
    b = b.dropna(subset=["imdb_id", "us_release_date"])
    b = b.sort_values("us_release_date").drop_duplicates("imdb_id", keep="first")

    films = b.merge(tmdb, on="imdb_id", how="left", suffixes=("", "_tmdb"))
    films = films.rename(columns={"us_release_date": "release_date"})
    films["release_date"] = pd.to_datetime(films["release_date"])
    films["production_company"] = films["production_companies"].str.split("|").str[0]

    # US date check against TMDB's US theatrical date.
    tmdb_us = pd.to_datetime(films["us_theatrical_date_tmdb"], errors="coerce")
    films["date_gap_days"] = (films["release_date"] - tmdb_us).dt.days
    films["date_mismatch"] = films["date_gap_days"].abs() > DATE_TOLERANCE_DAYS

    # Budget: TMDB value, junk under $100k removed (P4).
    films["production_budget_raw"] = films["budget_tmdb"]
    films = clean_budget(films)

    # Runtimes under an hour are double bills or event screenings with a
    # single TMDB entry; treat them as unknown.
    films["runtime"] = pd.to_numeric(films["runtime"], errors="coerce")
    films.loc[films["runtime"] < 60, "runtime"] = np.nan

    # No target for films inside the embargo window.
    age = (pd.Timestamp(pull_date) - films["release_date"]).dt.days
    too_new = age < TARGET_EMBARGO_DAYS
    films.loc[too_new, ["target_dom_7day", "target_dom_3day"]] = np.nan

    for col in ("target_dom_7day", "target_dom_3day", "production_budget_raw", "dom_gross"):
        films[f"{col}_adj"] = to_constant_dollars(films[col].astype("float64"), films["release_date"], cpi)
    films["cpi_base_month"] = cpi.index.max().strftime("%Y-%m")

    films["release_year"] = films["release_date"].dt.year
    return films.sort_values("release_date").reset_index(drop=True)


def distributor_changes(films: pd.DataFrame, v1: pd.DataFrame) -> pd.DataFrame:
    """Old (v1, TMDB production company) against new (box office) distributor."""
    old = v1[["imdb_id", "distributor"]].dropna(subset=["imdb_id"]).drop_duplicates("imdb_id")
    old = old.rename(columns={"distributor": "v1_distributor"})
    m = films[["imdb_id", "title", "release_date", "distributor"]].merge(old, on="imdb_id", how="inner")
    m["changed"] = m["v1_distributor"].fillna("") != m["distributor"].fillna("")
    return m
