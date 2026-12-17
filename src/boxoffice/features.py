"""Feature builder (step 4 of the rebuild).

``build_features(films, as_of)`` will return one row per film using only what
was known on ``as_of``. The same function serves training and prediction, so a
prediction row for a past film matches its training row exactly.

Two forecast models are planned:
    v2-early  180 days before US release
    v2-late    30 days before US release

``tests/test_no_leakage.py`` checks every column name this module declares
against the list of banned columns.
"""

from __future__ import annotations

import pandas as pd

# Columns the model is allowed to train on. Filled in during step 4; each
# addition is checked by tests/test_no_leakage.py.
FEATURE_COLUMNS: list[str] = []

TARGET = "target_dom_7day"


def build_features(films: pd.DataFrame, as_of: pd.Timestamp | str) -> pd.DataFrame:
    """Return the feature matrix as it stood on ``as_of``."""
    raise NotImplementedError("Feature builder arrives in step 4 of the rebuild.")
