"""Training and backtesting (steps 5 and 6 of the rebuild).

Target: log1p of 7-day domestic gross in constant dollars, with the 3-day
opening weekend as a second target. CatBoost, LightGBM and XGBoost compete with
quantile loss at the 10th, 50th and 90th percentiles. The median is the
forecast and the 10th to 90th range is the interval.

Evaluation is rolling origin from 2017: train on all earlier releases, test on
one year, repeat. The December 2025 to December 2026 releases are scored once,
at the end.
"""

from __future__ import annotations

QUANTILES: tuple[float, ...] = (0.1, 0.5, 0.9)
ROLLING_START_YEAR = 2017
CANDIDATES: tuple[str, ...] = ("catboost", "lightgbm", "xgboost")
BASELINES: tuple[str, ...] = ("budget_only", "predecessor_opening", "genre_budget_band_median")
