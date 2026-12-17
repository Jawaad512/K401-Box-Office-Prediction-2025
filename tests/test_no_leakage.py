"""Guard against features that a pre-release forecast cannot know.

The banned list lives here, not in the package, so code changes cannot quietly
weaken it. See "What is banned from v2" in the audit and v2 plan.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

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


@pytest.mark.skip(reason="Needs build_features(films, as_of), step 4 of the rebuild")
def test_no_feature_is_dated_on_or_after_as_of():
    """Every feature value must come from data dated before as_of."""
