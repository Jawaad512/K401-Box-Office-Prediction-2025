"""Data checks on data/processed/films.parquet. Skipped until a refresh has run."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

FILMS = Path(__file__).resolve().parents[1] / "data" / "processed" / "films.parquet"

pytestmark = pytest.mark.skipif(not FILMS.exists(), reason="Run python -m boxoffice.ingest first")


@pytest.fixture(scope="module")
def films() -> pd.DataFrame:
    return pd.read_parquet(FILMS)


@pytest.mark.parametrize("col", ["imdb_id", "tmdb_id", "release_id"])
def test_ids_unique(films, col):
    ids = films[col].dropna()
    assert ids.is_unique, ids[ids.duplicated()].head().tolist()


def test_target_is_sum_of_seven_days(films):
    t = films.dropna(subset=["target_dom_7day"])
    days = t[[f"rev_day_{k}" for k in range(1, 8)]]
    assert days.notna().all(axis=None)
    assert (days.sum(axis=1) - t["target_dom_7day"]).abs().max() < 1


def test_lifetime_at_least_seven_day(films):
    t = films.dropna(subset=["target_dom_7day", "dom_gross"])
    assert (t["dom_gross"] + 1 >= t["target_dom_7day"]).all()


def test_lifetime_complete_flag(films):
    age = (pd.to_datetime(films["lifetime_captured"]) - films["release_date"]).dt.days
    assert not films.loc[age < 120, "lifetime_complete"].fillna(False).astype(bool).any()


def test_release_dates(films):
    friday_share = (films["release_date"].dt.day_of_week.isin([4])).mean()
    assert friday_share > 0.8, friday_share
    bad = films[films["date_mismatch"].fillna(False).astype(bool)]
    # Mismatches are allowed only when listed in the report; keep the count visible.
    assert len(bad) / len(films) < 0.05, bad[["title", "release_date", "us_theatrical_date_tmdb"]].head(20)


def test_opening_theaters_in_range(films):
    th = films["list_opening_theaters"]
    assert th.between(600, 5000).all(), films.loc[~th.between(600, 5000), ["title", "list_opening_theaters"]]


def test_budget_and_runtime(films):
    b = films["production_budget_raw"].dropna()
    assert (b >= 100_000).all()
    r = films["runtime"].dropna()
    assert (r >= 60).all(), films.loc[films["runtime"] < 60, ["title", "runtime"]]


def test_no_target_inside_embargo(films):
    pull = pd.to_datetime(films["pull_date"]).max()
    recent = films[(pull - films["release_date"]).dt.days < 7]
    assert recent["target_dom_7day"].isna().all()
