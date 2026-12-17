import numpy as np
import pandas as pd

from boxoffice.clean import clean_budget


def test_junk_budgets_become_missing_and_are_flagged():
    films = pd.DataFrame({"production_budget_raw": [5, 93, 120, 99_999, 100_000, 150_000_000, np.nan]})
    out = clean_budget(films)
    assert out["production_budget_raw"].isna().tolist() == [True, True, True, True, False, False, True]
    assert out["budget_missing"].tolist() == [True, True, True, True, False, False, True]
    # The input frame is left untouched.
    assert films["production_budget_raw"].iloc[0] == 5
