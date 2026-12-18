"""Guard against features that a pre-release forecast cannot know.

The banned list lives here, not in the package, so code changes cannot quietly
weaken it. See "What is banned from v2" in the audit and v2 plan.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from boxoffice import features

REPO = Path(__file__).resolve().parents[1]

# Exact column names that must never reach a training matrix.
BANNED_COLUMNS = frozenset(
    {
        # Theater counts and everything built from them or from the film's own run
        "opening_theaters",
        "hype_cluster",
        "decay_cluster",
        "perf_ratio",
        "calendar_ratio",
        "release_tier",  # v1 tiers were cut from theater counts
        # The film's own gross
        "target_dom_7day",
        "target_dom_7day_adj",
        "target_dom_3day",
        "target_dom_3day_adj",
        "dom_gross",
        "dom_gross_adj",
        "bom_dom_lifetime",
        "bom_intl_lifetime",
        "bom_ww_lifetime",
        # Measured after release
        "popularity",
        "vote_count",
        "vote_average",
        "audience_score",
        "awards",
        # Arrive in the final days; reserved for a possible later model
        "critic_score",
        "presales",
    }
)

# Patterns for families of banned columns (daily theaters, ranks and revenue).
BANNED_PATTERNS = (
    re.compile(r"^theaters_day_\d+$"),
    re.compile(r"^rank_day_\d+$"),
    re.compile(r"^rev_day_\d+$"),
    re.compile(r"theater", re.IGNORECASE),
    re.compile(r"lifetime", re.IGNORECASE),
)


def banned(columns) -> list[str]:
    """Return the columns that match the banned list or a banned pattern."""
    hits = []
    for col in columns:
        name = str(col)
        if name in BANNED_COLUMNS or any(p.search(name) for p in BANNED_PATTERNS):
            hits.append(name)
    return hits


def test_declared_features_are_clean():
    assert banned(features.FEATURE_COLUMNS) == []


def test_target_is_not_a_feature():
    assert features.TARGET not in features.FEATURE_COLUMNS


def test_checker_catches_the_v1_leaks():
    """The v1 feature list used theater counts; the checker must flag them."""
    v1_columns = json.loads((REPO / "v1" / "Artifacts" / "feature_columns.json").read_text())
    hits = set(banned(v1_columns))
    assert {"opening_theaters", "hype_cluster", "release_tier"} <= hits


@pytest.mark.parametrize(
    "name",
    ["theaters_day_1", "rank_day_7", "rev_day_3", "opening_theaters_log", "bom_ww_lifetime"],
)
def test_checker_catches_variants(name):
    assert banned([name]) == [name]


def _toy_films() -> pd.DataFrame:
    rows = []
    for k in range(40):
        rows.append({
            "imdb_id": f"tt{k:07d}", "release_date": pd.Timestamp("2015-01-02") + pd.Timedelta(weeks=4 * k),
            "target_dom_7day_adj": 1e7 * (1 + k % 5), "dom_gross_adj": 3e7 * (1 + k % 5),
            "production_budget_raw_adj": 5e7, "runtime": 110, "original_language": "en",
            "origin_country": "US", "genres": "Action|Comedy", "mpaa_rating": "PG-13",
            "distributor": "Studio A", "collection_id": 1 if k % 10 == 0 else np.nan,
            "director_ids": "100" if k % 3 == 0 else "101", "cast_ids": "200|201|202", "writer_ids": "300",
        })
    return pd.DataFrame(rows)


def test_features_ignore_films_known_after_as_of():
    films = _toy_films()
    target = films.iloc[[30]]
    base = features.build_features(target, history=films, horizon_days=180)
    # A film whose result arrives after as_of: change it wildly; nothing may move.
    a = base["as_of"].iloc[0]
    later = films["release_date"] + pd.Timedelta(days=7) > a
    assert later.any()
    poisoned = films.copy()
    poisoned.loc[later & (poisoned.index != 30), "target_dom_7day_adj"] *= 1000
    again = features.build_features(target, history=poisoned, horizon_days=180)
    pd.testing.assert_frame_equal(base.drop(columns=["comp_budget_same_week_log"]),
                                  again.drop(columns=["comp_budget_same_week_log"]))


def test_own_outcome_does_not_matter():
    films = _toy_films()
    target = films.iloc[[30]]
    base = features.build_features(target, history=films, horizon_days=30)
    changed = films.copy()
    changed.loc[30, ["target_dom_7day_adj", "dom_gross_adj"]] = [1.0, 1.0]
    again = features.build_features(changed.iloc[[30]], history=changed, horizon_days=30)
    pd.testing.assert_frame_equal(base, again)


def test_prediction_row_matches_training_row():
    films = _toy_films()
    train = features.build_features(films, horizon_days=180)
    one = films.iloc[[25]].copy()
    one["target_dom_7day_adj"] = np.nan  # as if unreleased
    pred = features.build_features(one, history=films, horizon_days=180)
    pd.testing.assert_frame_equal(train.loc[[25]], pred)


def test_as_of_must_precede_release():
    films = _toy_films()
    with pytest.raises(ValueError):
        features.build_features(films.iloc[[5]], history=films, as_of=films.loc[5, "release_date"])
