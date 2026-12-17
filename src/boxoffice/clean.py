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
