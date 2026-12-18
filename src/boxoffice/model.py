"""Training, backtesting and saving (steps 5 and 6 of the rebuild).

Target: log1p of 7-day domestic gross in constant dollars. CatBoost, LightGBM
and XGBoost compete with quantile loss at the 10th, 50th and 90th
percentiles, one configuration for all three. The median is the forecast and
the 10th to 90th range is the interval.

Evaluation is rolling origin from 2017: train on every film whose 7-day result
was known before 1 January of the test year, test on that year, repeat. The
December 2025 to December 2026 releases are the holdout, scored once by
``score_holdout``.

Run:  python -m boxoffice.model backtest   |   python -m boxoffice.model fit
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import features as F

QUANTILES: tuple[float, ...] = (0.1, 0.5, 0.9)
ROLLING_START_YEAR = 2017
HOLDOUT_START = pd.Timestamp("2025-12-01")
CANDIDATES: tuple[str, ...] = ("catboost", "lightgbm", "xgboost")
BASELINES: tuple[str, ...] = ("budget_only", "predecessor_opening", "genre_budget_band_median")
SEED = 42


# ------------------------------------------------------------------ learners

def _fit_quantile(name: str, X: pd.DataFrame, y: pd.Series, q: float):
    if name == "catboost":
        from catboost import CatBoostRegressor

        m = CatBoostRegressor(loss_function=f"Quantile:alpha={q}", iterations=800, depth=6,
                              learning_rate=0.04, l2_leaf_reg=5, random_seed=SEED, verbose=False,
                              allow_writing_files=False)
    elif name == "lightgbm":
        from lightgbm import LGBMRegressor

        m = LGBMRegressor(objective="quantile", alpha=q, n_estimators=800, learning_rate=0.03,
                          num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, reg_lambda=5, random_state=SEED, verbose=-1)
    elif name == "xgboost":
        from xgboost import XGBRegressor

        m = XGBRegressor(objective="reg:quantileerror", quantile_alpha=q, n_estimators=800,
                         learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                         reg_lambda=5, random_state=SEED)
    else:
        raise ValueError(name)
    m.fit(X, y)
    return m


@dataclass
class QuantileModel:
    """Quantile boosters with a conformal correction of the 10-90 interval.

    Quantile boosting tends to give intervals that are too narrow. The latest
    20% of the training films (by release date) are held back once to measure
    how far outside the raw interval actual results fall; the interval is then
    widened by that amount (conformalized quantile regression) and the models
    are refit on all training films.
    """

    name: str
    models: dict
    margin: float = 0.0

    @classmethod
    def fit(cls, name: str, X: pd.DataFrame, y: pd.Series, calibrate: bool = True) -> "QuantileModel":
        margin = 0.0
        if calibrate and len(X) >= 200:
            cut = int(len(X) * 0.8)  # X is ordered by release date
            inner = cls(name, {q: _fit_quantile(name, X.iloc[:cut], y.iloc[:cut], q) for q in (0.1, 0.9)})
            lo = inner.models[0.1].predict(X.iloc[cut:])
            hi = inner.models[0.9].predict(X.iloc[cut:])
            lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
            yc = y.iloc[cut:].to_numpy()
            scores = np.maximum(lo - yc, yc - hi)
            level = min(1.0, 0.8 * (1 + 1 / len(yc)))
            margin = float(np.quantile(scores, level))
        return cls(name, {q: _fit_quantile(name, X, y, q) for q in QUANTILES}, margin)

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        p = pd.DataFrame({f"q{int(q * 100)}": self.models[q].predict(X) for q in QUANTILES}, index=X.index)
        arr = np.sort(p.to_numpy(), axis=1)  # keep the quantiles ordered
        out = pd.DataFrame(arr, index=X.index, columns=p.columns)
        out["q10"] = np.minimum(out["q10"] - self.margin, out["q50"])
        out["q90"] = np.maximum(out["q90"] + self.margin, out["q50"])
        return out


# ----------------------------------------------------------------- baselines

def _residual_quantiles(resid: np.ndarray) -> tuple[float, float]:
    return float(np.quantile(resid, 0.1)), float(np.quantile(resid, 0.9))


def baseline_predict(name: str, Xtr: pd.DataFrame, ytr: pd.Series, Xte: pd.DataFrame,
                     genres_tr: pd.Series, genres_te: pd.Series) -> pd.DataFrame:
    """Median forecast plus an interval from training residual quantiles."""
    med_budget = Xtr.loc[Xtr["budget_missing"] == 0, "budget_log"].median()

    def budget_fit(X):
        return np.where(X["budget_missing"] == 1, med_budget, X["budget_log"])

    b_tr, b_te = budget_fit(Xtr), budget_fit(Xte)
    slope, intercept = np.polyfit(b_tr, ytr, 1)
    base_tr, base_te = intercept + slope * b_tr, intercept + slope * b_te

    if name == "budget_only":
        fit_tr, fit_te = base_tr, base_te
    elif name == "predecessor_opening":
        has_tr = Xtr["parent_7day_log"].notna().to_numpy()
        shift = float(np.median((ytr - Xtr["parent_7day_log"])[has_tr])) if has_tr.any() else 0.0
        fit_tr = np.where(has_tr, Xtr["parent_7day_log"] + shift, base_tr)
        has_te = Xte["parent_7day_log"].notna().to_numpy()
        fit_te = np.where(has_te, Xte["parent_7day_log"] + shift, base_te)
    elif name == "genre_budget_band_median":
        edges = np.quantile(b_tr, [0.25, 0.5, 0.75])
        band_tr, band_te = np.digitize(b_tr, edges), np.digitize(b_te, edges)
        key_tr = genres_tr.fillna("").str.split("|").str[0] + "_" + pd.Series(band_tr, index=Xtr.index).astype(str)
        key_te = genres_te.fillna("").str.split("|").str[0] + "_" + pd.Series(band_te, index=Xte.index).astype(str)
        med = ytr.groupby(key_tr).median()
        counts = ytr.groupby(key_tr).size()
        med = med[counts >= F.MIN_LEVEL_FILMS]
        band_med = ytr.groupby(band_tr).median()
        fit_tr = key_tr.map(med).fillna(pd.Series(band_tr, index=Xtr.index).map(band_med)).to_numpy()
        fit_te = key_te.map(med).fillna(pd.Series(band_te, index=Xte.index).map(band_med)).to_numpy()
    else:
        raise ValueError(name)
    lo, hi = _residual_quantiles(ytr.to_numpy() - fit_tr)
    return pd.DataFrame({"q10": fit_te + lo, "q50": fit_te, "q90": fit_te + hi}, index=Xte.index)


# ------------------------------------------------------------------- metrics

def pinball(y: np.ndarray, pred: np.ndarray, q: float) -> float:
    d = y - pred
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def metrics(y_log: pd.Series, p: pd.DataFrame) -> dict:
    y = y_log.to_numpy()
    actual, fc = np.expm1(y), np.expm1(p["q50"].to_numpy())
    ape = np.abs(fc - actual) / actual
    return {
        "films": int(len(y)),
        "median_ape": float(np.median(ape)),
        "share_within_25pct": float(np.mean(ape <= 0.25)),
        "mae_log": float(np.mean(np.abs(y - p["q50"].to_numpy()))),
        "r2_log": float(1 - np.sum((y - p["q50"]) ** 2) / np.sum((y - y.mean()) ** 2)),
        "pinball_mean": float(np.mean([pinball(y, p[f"q{int(q * 100)}"].to_numpy(), q) for q in QUANTILES])),
        "coverage_10_90": float(np.mean((y >= p["q10"]) & (y <= p["q90"]))),
    }


def calibration_by_decile(y_log: pd.Series, p: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame({"y": y_log, "q50": p["q50"], "q10": p["q10"], "q90": p["q90"]})
    d["decile"] = pd.qcut(d["q50"], 10, labels=False, duplicates="drop")
    g = d.groupby("decile")
    return pd.DataFrame({
        "films": g.size(),
        "predicted_median_$M": np.expm1(g["q50"].median()) / 1e6,
        "actual_median_$M": np.expm1(g["y"].median()) / 1e6,
        "coverage_10_90": g.apply(lambda x: ((x.y >= x.q10) & (x.y <= x.q90)).mean(), include_groups=False),
    })


# ------------------------------------------------------------------ backtest

def load_inputs(root: Path = Path("data")):
    films = pd.read_parquet(root / "processed" / "films.parquet")
    films["release_date"] = pd.to_datetime(films["release_date"])
    wiki_p = root / "interim" / "wiki_views.parquet"
    coll_p = root / "interim" / "tmdb_collections.parquet"
    wiki = pd.read_parquet(wiki_p) if wiki_p.exists() else None
    coll = pd.read_parquet(coll_p) if coll_p.exists() else None
    return films, wiki, coll


def backtest(films: pd.DataFrame, model: str, wiki=None, collections=None,
             learners=CANDIDATES + BASELINES, log=print) -> pd.DataFrame:
    """Per test year and learner: metrics. Holdout films are never touched."""
    pre = films[films["release_date"] < HOLDOUT_START]
    X, y = F.training_frame(pre, model, wiki=wiki, collections=collections)
    order = pre.loc[X.index, "release_date"].sort_values(kind="stable").index
    X, y = X.loc[order], y.loc[order]
    rd = pre.loc[X.index, "release_date"]
    genres = pre.loc[X.index, "genres"]
    rows, preds = [], []
    last_year = int(rd.max().year)
    for year in range(ROLLING_START_YEAR, last_year + 1):
        start = pd.Timestamp(f"{year}-01-01")
        tr = rd + pd.Timedelta(days=F.KNOWN_AFTER_DAYS) < start
        te = (rd >= start) & (rd < pd.Timestamp(f"{year + 1}-01-01"))
        if te.sum() == 0:
            continue
        for name in learners:
            if name in CANDIDATES:
                p = QuantileModel.fit(name, X[tr], y[tr]).predict(X[te])
            else:
                p = baseline_predict(name, X[tr], y[tr], X[te], genres[tr], genres[te])
            rows.append({"model": model, "learner": name, "test_year": year, **metrics(y[te], p)})
            preds.append(p.assign(learner=name, test_year=year, y=y[te]))
        log(f"  {model} {year}: {int(tr.sum())} train, {int(te.sum())} test")
    return pd.DataFrame(rows), pd.concat(preds)


def pick_winner(res: pd.DataFrame) -> str:
    """Lowest mean pinball across folds; a lead within the fold spread is a tie,
    settled for the simpler model (order of CANDIDATES is simplest-last, so we
    prefer by the listed simplicity order below)."""
    simplicity = {"lightgbm": 0, "xgboost": 1, "catboost": 2}
    c = res[res["learner"].isin(CANDIDATES)].groupby("learner")["pinball_mean"].agg(["mean", "std"])
    best = c["mean"].idxmin()
    tied = c.index[c["mean"] <= c.loc[best, "mean"] + c.loc[best, "std"] / np.sqrt(res["test_year"].nunique())]
    return min(tied, key=lambda n: simplicity[n])


def write_backtest_report(results: dict, path: Path = Path("reports/backtest.md")) -> None:
    lines = ["# Backtest", "",
             "Rolling origin from 2017: train on films known before 1 January, test on that year. "
             "Constant dollars. No theater counts. Holdout (Dec 2025 onward) not used.", ""]
    for model, (res, preds, winner) in results.items():
        lines += [f"## {model} (forecast {F.HORIZONS[model]} days before release)", "",
                  f"Winner on pinball loss: **{winner}**.", "",
                  "### Mean across test years", "",
                  "| Learner | Median % error | Within 25% | MAE (log) | R² (log) | Pinball | 10–90 coverage |",
                  "|---|---|---|---|---|---|---|"]
        agg = res.groupby("learner")[["median_ape", "share_within_25pct", "mae_log", "r2_log", "pinball_mean",
                                      "coverage_10_90"]].mean().sort_values("pinball_mean")
        for name, r in agg.iterrows():
            lines.append(f"| {name} | {r.median_ape:.0%} | {r.share_within_25pct:.0%} | {r.mae_log:.3f} | "
                         f"{r.r2_log:.2f} | {r.pinball_mean:.4f} | {r.coverage_10_90:.0%} |")
        lines += ["", "### By test year (winner)", "", "| Year | Films | Median % error | R² (log) | Coverage |",
                  "|---|---|---|---|---|"]
        for _, r in res[res["learner"] == winner].iterrows():
            lines.append(f"| {r.test_year} | {r.films} | {r.median_ape:.0%} | {r.r2_log:.2f} | {r.coverage_10_90:.0%} |")
        w = preds[preds["learner"] == winner]
        cal = calibration_by_decile(w["y"], w)
        lines += ["", "### Calibration by predicted decile (winner, all test years)", "",
                  "| Decile | Films | Predicted median | Actual median | 10–90 coverage |", "|---|---|---|---|---|"]
        for d, r in cal.iterrows():
            lines.append(f"| {int(d) + 1} | {int(r.films)} | ${r['predicted_median_$M']:.1f}M | "
                         f"${r['actual_median_$M']:.1f}M | {r.coverage_10_90:.0%} |")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------- final fit

def fit_final(films: pd.DataFrame, model: str, learner: str, wiki=None, collections=None,
              out_dir: Path = Path("models")) -> Path:
    """Refit on every film released before the holdout and save it."""
    import pickle

    pre = films[films["release_date"] < HOLDOUT_START]
    X, y = F.training_frame(pre, model, wiki=wiki, collections=collections)
    order = pre.loc[X.index, "release_date"].sort_values(kind="stable").index
    X, y = X.loc[order], y.loc[order]
    qm = QuantileModel.fit(learner, X, y)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{model}.pkl"
    with open(path, "wb") as fh:
        pickle.dump({"model": qm, "features": list(X.columns), "learner": learner,
                     "trained_through": str(pre["release_date"].max().date()),
                     "data_pulled": str(films["pull_date"].max()), "films": int(len(X))}, fh)
    return path


def contributions(bundle: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Per-feature contributions to the median forecast (log scale), plus a bias column."""
    m = bundle["model"].models[0.5]
    name = bundle["learner"]
    if name == "lightgbm":
        c = m.predict(X, pred_contrib=True)
    elif name == "catboost":
        from catboost import Pool

        c = m.get_feature_importance(Pool(X), type="ShapValues")
    else:
        import xgboost as xgb

        c = m.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    return pd.DataFrame(c, index=X.index, columns=list(X.columns) + ["_base"])


def load_model(model: str, out_dir: Path = Path("models")) -> dict:
    import pickle

    with open(out_dir / f"{model}.pkl", "rb") as fh:
        return pickle.load(fh)


def score_holdout(films: pd.DataFrame, model: str, wiki=None, collections=None,
                  out_dir: Path = Path("models")) -> tuple[dict, pd.DataFrame]:
    bundle = load_model(model, out_dir)
    hold = films[(films["release_date"] >= HOLDOUT_START)].dropna(subset=[F.TARGET])
    X = F.build_features(hold, history=films, horizon_days=F.HORIZONS[model],
                         wiki=wiki if model == "v2-late" else None, collections=collections)[bundle["features"]]
    p = bundle["model"].predict(X)
    y = pd.Series(np.log1p(hold[F.TARGET]), index=hold.index)
    detail = hold[["title", "release_date"]].assign(
        actual_M=hold[F.TARGET] / 1e6, forecast_M=np.expm1(p["q50"]) / 1e6,
        low_M=np.expm1(p["q10"]) / 1e6, high_M=np.expm1(p["q90"]) / 1e6)
    return metrics(y, p), detail


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["backtest", "fit", "holdout"])
    ap.add_argument("--models", default="v2-early,v2-late")
    a = ap.parse_args(argv)
    films, wiki, coll = load_inputs()
    models = a.models.split(",")
    winners_path = Path("reports/winners.json")
    if a.command == "backtest":
        results = {}
        for m in models:
            res, preds = backtest(films, m, wiki, coll)
            res.to_csv(f"reports/backtest_{m}.csv", index=False)
            win = pick_winner(res)
            results[m] = (res, preds, win)
            keep = preds[preds["learner"] == win].join(films[["title", "release_date", "imdb_id"]])
            keep.to_parquet(f"reports/backtest_predictions_{m}.parquet")
        write_backtest_report(results)
        winners_path.write_text(json.dumps({m: r[2] for m, r in results.items()}, indent=2))
        print(json.dumps({m: r[2] for m, r in results.items()}))
    elif a.command == "fit":
        winners = json.loads(winners_path.read_text())
        for m in models:
            print(fit_final(films, m, winners[m], wiki, coll))
    else:
        for m in models:
            met, detail = score_holdout(films, m, wiki, coll)
            detail.to_csv(f"reports/holdout_{m}.csv", index=False)
            print(m, json.dumps(met, indent=2))


if __name__ == "__main__":
    main()
