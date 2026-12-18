"""Feature builder (step 4 of the rebuild).

``build_features(films, history, as_of=...)`` returns one row per film using
only what was known on that film's forecast date. The same function serves
training and prediction, so a prediction row for a past film matches its
training row exactly.

Two forecast models:
    v2-early  180 days before US release
    v2-late    30 days before US release (adds Wikipedia interest)

Rules that keep the features honest:
  * A past film's 7-day gross counts only once it was known: release date plus
    7 days on or before ``as_of``. Its lifetime gross (for legs) counts only
    after 120 days.
  * Every track record (distributor, director, cast, franchise, market) is
    computed from those films alone, per film, so no statistic is fitted on
    the whole dataset (fixes L1 to L4).
  * Nothing from the film's own run, and no theater count, is used.

Known approximation: competition uses the final release calendar, not the
calendar as it stood on ``as_of``. Dates that moved after ``as_of`` are not
recoverable from current sources.

``tests/test_no_leakage.py`` checks FEATURE_COLUMNS against the banned list.
"""

from __future__ import annotations

from bisect import bisect_right

import numpy as np
import pandas as pd

TARGET = "target_dom_7day_adj"
TARGET_3DAY = "target_dom_3day_adj"
HORIZONS = {"v2-early": 180, "v2-late": 30}
KNOWN_AFTER_DAYS = 7
LEGS_AFTER_DAYS = 120
MIN_LEVEL_FILMS = 30
TRACK_YEARS = 3

GENRES = (
    "Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama", "Family",
    "Fantasy", "Horror", "Music", "Mystery", "Romance", "Science Fiction", "Thriller",
)
RATINGS = ("G", "PG", "PG-13", "R")

BASE_FEATURES = [
    "budget_log", "budget_missing", "runtime", "is_english", "is_us_origin",
    *[f"genre_{g.replace(' ', '_')}" for g in GENRES], "genre_count",
    *[f"rating_{r.replace('-', '')}" for r in RATINGS],
    "release_month", "release_week", "is_holiday_window", "is_summer", "release_dow_friday",
    "franchise_entry", "franchise_prior_known", "parent_7day_log", "franchise_mean_7day_log",
    "franchise_last_ratio_log", "parent_legs", "years_since_parent",
    "dist_median_7day_log", "dist_film_count", "dist_is_other",
    "director_prior_films", "director_median_7day_log", "director_best_7day_log",
    "cast_prior_films", "cast_median_7day_log", "cast_best_7day_log",
    "writer_prior_films",
    "market_trailing_365_log", "market_trailing_365_vs_prior",
    "comp_wide_same_week", "comp_budget_same_week_log", "comp_same_genre_same_week",
    "horizon_days",
]
WIKI_FEATURES = ["wiki_views_log", "wiki_views_trend", "wiki_days_observed"]
FEATURE_COLUMNS: list[str] = BASE_FEATURES + WIKI_FEATURES


def _log(x):
    return np.log1p(np.asarray(x, dtype="float64"))


def _split(s: pd.Series) -> list[list[str]]:
    return [[t for t in str(v).split("|") if t and t != "nan"] if isinstance(v, str) else [] for v in s]


class _History:
    """Past films sorted by the day their 7-day gross became known."""

    def __init__(self, history: pd.DataFrame):
        h = history.dropna(subset=[TARGET, "release_date"]).copy()
        h["known"] = h["release_date"] + pd.Timedelta(days=KNOWN_AFTER_DAYS)
        h["y"] = _log(h[TARGET])
        h = h.sort_values("known").reset_index(drop=True)
        self.h = h
        self.known = h["known"].to_numpy()
        self.by_person: dict[str, dict[str, list]] = {}
        for role, col in (("director", "director_ids"), ("cast", "cast_ids"), ("writer", "writer_ids")):
            idx: dict[str, list] = {}
            if col in h:
                for i, ids in enumerate(_split(h[col])):
                    for pid in ids[: 3 if role == "cast" else None]:
                        idx.setdefault(pid, []).append(i)
            self.by_person[role] = idx
        self.by_dist: dict[str, list] = {}
        for i, d in enumerate(h["distributor"].fillna("")):
            self.by_dist.setdefault(d, []).append(i)
        self.by_coll: dict = {}
        for i, c in enumerate(h.get("collection_id", pd.Series(dtype=float))):
            if pd.notna(c):
                self.by_coll.setdefault(int(c), []).append(i)

    def n_known(self, as_of) -> int:
        return int(np.searchsorted(self.known, np.datetime64(as_of), side="right"))

    def rows(self, ids: list[int], as_of) -> list[int]:
        cut = self.n_known(as_of)
        return ids[: bisect_right(ids, cut - 1)]


def build_features(
    films: pd.DataFrame,
    history: pd.DataFrame | None = None,
    as_of: pd.Series | pd.Timestamp | str | None = None,
    horizon_days: int | None = None,
    wiki: pd.DataFrame | None = None,
    collections: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Feature matrix, one row per film in ``films``, index preserved.

    Give either ``as_of`` (a date, or a Series aligned with ``films``) or
    ``horizon_days`` (as_of = release date minus the horizon). ``history`` is
    the table of past films with outcomes; it defaults to ``films``.
    """
    f = films.copy()
    f["release_date"] = pd.to_datetime(f["release_date"])
    if as_of is None:
        if horizon_days is None:
            raise ValueError("Give as_of or horizon_days")
        f["as_of"] = f["release_date"] - pd.Timedelta(days=horizon_days)
    elif isinstance(as_of, pd.Series):
        f["as_of"] = pd.to_datetime(as_of.reindex(f.index))
    else:
        f["as_of"] = pd.Timestamp(as_of)
    if (f["as_of"] >= f["release_date"]).any():
        raise ValueError("as_of must be before the release date for every film")

    hist_df = (history if history is not None else films).copy()
    hist_df["release_date"] = pd.to_datetime(hist_df["release_date"])
    H = _History(hist_df)
    h = H.h

    out = pd.DataFrame(index=f.index)
    out["as_of"] = f["as_of"]
    out["horizon_days"] = (f["release_date"] - f["as_of"]).dt.days

    # --- film facts known when the film is announced
    budget = f.get("production_budget_raw_adj", f.get("production_budget_raw"))
    out["budget_log"] = _log(budget)
    out["budget_missing"] = budget.isna().astype(int)
    out["runtime"] = pd.to_numeric(f.get("runtime"), errors="coerce")
    out["is_english"] = (f.get("original_language") == "en").astype(int)
    out["is_us_origin"] = f.get("origin_country", pd.Series("", index=f.index)).fillna("").str.contains("US").astype(int)
    genres = _split(f.get("genres", pd.Series("", index=f.index)))
    for g in GENRES:
        out[f"genre_{g.replace(' ', '_')}"] = [int(g in gl) for gl in genres]
    out["genre_count"] = [len(gl) for gl in genres]
    rating = f.get("mpaa_rating", pd.Series("", index=f.index)).fillna("")
    for r in RATINGS:
        out[f"rating_{r.replace('-', '')}"] = (rating == r).astype(int)

    # --- calendar
    rd = f["release_date"]
    out["release_month"] = rd.dt.month
    out["release_week"] = rd.dt.isocalendar().week.astype(int).to_numpy()
    md = rd.dt.month * 100 + rd.dt.day
    out["is_holiday_window"] = (
        (md >= 1120) & (md <= 1231) | (md <= 105) | ((md >= 523) & (md <= 531)) | ((md >= 701) & (md <= 707))
    ).astype(int)
    out["is_summer"] = rd.dt.month.isin([5, 6, 7, 8]).astype(int)
    out["release_dow_friday"] = (rd.dt.day_of_week == 4).astype(int)

    # --- per-film track records from films known on as_of
    hy = h["y"].to_numpy()
    hrd = h["release_date"].to_numpy()
    hdom = h.get("dom_gross_adj", pd.Series(np.nan, index=h.index)).to_numpy(dtype="float64")
    htarget = h[TARGET].to_numpy(dtype="float64")
    coll_dates = _collection_dates(collections)

    feats: dict[str, list] = {c: [] for c in [
        "franchise_entry", "franchise_prior_known", "parent_7day_log", "franchise_mean_7day_log",
        "franchise_last_ratio_log", "parent_legs", "years_since_parent",
        "dist_median_7day_log", "dist_film_count", "dist_is_other",
        "director_prior_films", "director_median_7day_log", "director_best_7day_log",
        "cast_prior_films", "cast_median_7day_log", "cast_best_7day_log", "writer_prior_films",
        "market_trailing_365_log", "market_trailing_365_vs_prior",
    ]}
    dirs, casts, writers = (_split(f.get(c, pd.Series("", index=f.index))) for c in ("director_ids", "cast_ids", "writer_ids"))
    for i, (idx, row) in enumerate(f.iterrows()):
        a = row["as_of"]
        a64 = np.datetime64(a)
        own = row.get("imdb_id")

        # Franchise: earlier entries of the same TMDB collection.
        coll = row.get("collection_id")
        prior = []
        if pd.notna(coll):
            prior = [j for j in H.rows(H.by_coll.get(int(coll), []), a) if h.at[j, "imdb_id"] != own and hrd[j] < np.datetime64(row["release_date"])]
            prior.sort(key=lambda j: hrd[j])
        entries_before = coll_dates.get(int(coll), []) if pd.notna(coll) else []
        n_before = sum(1 for d in entries_before if d < row["release_date"])
        feats["franchise_entry"].append(n_before + 1 if pd.notna(coll) else 0)
        feats["franchise_prior_known"].append(len(prior))
        if prior:
            last = prior[-1]
            feats["parent_7day_log"].append(hy[last])
            feats["franchise_mean_7day_log"].append(float(np.mean(hy[prior])))
            feats["franchise_last_ratio_log"].append(hy[prior[-1]] - hy[prior[-2]] if len(prior) > 1 else np.nan)
            legs_ok = hrd[last] + np.timedelta64(LEGS_AFTER_DAYS, "D") <= a64
            feats["parent_legs"].append(hdom[last] / htarget[last] if legs_ok and htarget[last] > 0 else np.nan)
            feats["years_since_parent"].append((row["release_date"] - pd.Timestamp(hrd[last])).days / 365.25)
        else:
            for c in ("parent_7day_log", "franchise_mean_7day_log", "franchise_last_ratio_log", "parent_legs", "years_since_parent"):
                feats[c].append(np.nan)
        if n_before and not prior and entries_before:
            feats["years_since_parent"][-1] = (row["release_date"] - max(d for d in entries_before if d < row["release_date"])).days / 365.25

        # Distributor: films in the trailing TRACK_YEARS, at least MIN_LEVEL_FILMS.
        window_start = a64 - np.timedelta64(int(365.25 * TRACK_YEARS), "D")
        drows = [j for j in H.rows(H.by_dist.get(row.get("distributor") or "", []), a) if hrd[j] >= window_start]
        if len(drows) >= MIN_LEVEL_FILMS:
            feats["dist_median_7day_log"].append(float(np.median(hy[drows])))
            feats["dist_is_other"].append(0)
        else:
            feats["dist_median_7day_log"].append(np.nan)
            feats["dist_is_other"].append(1)
        feats["dist_film_count"].append(len(drows))

        # Talent: every earlier known film of the person.
        for role, ids, prefix in (("director", dirs[i], "director"), ("cast", casts[i][:3], "cast"), ("writer", writers[i], "writer")):
            rows_ = sorted({j for pid in ids for j in H.rows(H.by_person[role].get(pid, []), a)})
            feats[f"{prefix}_prior_films"].append(len(rows_))
            if prefix != "writer":
                feats[f"{prefix}_median_7day_log"].append(float(np.median(hy[rows_])) if rows_ else np.nan)
                feats[f"{prefix}_best_7day_log"].append(float(np.max(hy[rows_])) if rows_ else np.nan)

        # Market: total 7-day gross of films known in the last 365 days vs the 365 before.
        n = H.n_known(a)
        k = H.known[:n]
        last = htarget[:n][k > a64 - np.timedelta64(365, "D")].sum()
        before = htarget[:n][(k <= a64 - np.timedelta64(365, "D")) & (k > a64 - np.timedelta64(730, "D"))].sum()
        feats["market_trailing_365_log"].append(np.log1p(last))
        feats["market_trailing_365_vs_prior"].append(np.log1p(last) - np.log1p(before) if before > 0 else np.nan)

    for c, v in feats.items():
        out[c] = v

    # --- competition on the release calendar (see module note)
    cal = hist_df[["imdb_id", "release_date", "genres"]].copy()
    cal["budget"] = hist_df.get("production_budget_raw_adj", hist_df.get("production_budget_raw"))
    comp_n, comp_b, comp_g = [], [], []
    cal_rd = cal["release_date"].to_numpy()
    for i, (idx, row) in enumerate(f.iterrows()):
        r = np.datetime64(row["release_date"])
        m = (np.abs((cal_rd - r) / np.timedelta64(1, "D")) <= 3) & (cal["imdb_id"].to_numpy() != row.get("imdb_id"))
        comp_n.append(int(m.sum()))
        comp_b.append(float(np.log1p(np.nansum(cal["budget"].to_numpy(dtype="float64")[m]))))
        my = set(genres[i][:1])
        comp_g.append(int(sum(1 for gl in _split(cal.loc[m, "genres"]) if my & set(gl[:1]))))
    out["comp_wide_same_week"] = comp_n
    out["comp_budget_same_week_log"] = comp_b
    out["comp_same_genre_same_week"] = comp_g

    # --- Wikipedia interest up to as_of (v2-late only; missing before 2016)
    out[WIKI_FEATURES] = np.nan
    if wiki is not None and len(wiki):
        out[WIKI_FEATURES] = _wiki_features(f, wiki).reindex(out.index)

    return out


def _collection_dates(collections: pd.DataFrame | None) -> dict[int, list[pd.Timestamp]]:
    """Release dates of every entry of each collection, including pre-2002 ones."""
    if collections is None or collections.empty:
        return {}
    c = collections.dropna(subset=["release_date"]).copy()
    c["release_date"] = pd.to_datetime(c["release_date"], errors="coerce")
    return {int(k): sorted(g["release_date"].dropna()) for k, g in c.groupby("collection_id")}


def _wiki_features(f: pd.DataFrame, wiki: pd.DataFrame) -> pd.DataFrame:
    """Views in the 30 days before as_of, and the change against the 30 before."""
    w = wiki.copy()
    w["date"] = pd.to_datetime(w["date"])
    by = {k: g for k, g in w.groupby("imdb_id")}
    rows = {}
    for idx, row in f.iterrows():
        g = by.get(row.get("imdb_id"))
        if g is None:
            rows[idx] = (np.nan, np.nan, 0)
            continue
        a = row["as_of"]
        recent = g[(g["date"] < a) & (g["date"] >= a - pd.Timedelta(days=30))]["views"]
        prior = g[(g["date"] < a - pd.Timedelta(days=30)) & (g["date"] >= a - pd.Timedelta(days=60))]["views"]
        if recent.empty:
            rows[idx] = (np.nan, np.nan, 0)
            continue
        rows[idx] = (
            float(np.log1p(recent.sum())),
            float(np.log1p(recent.sum()) - np.log1p(prior.sum())) if not prior.empty else np.nan,
            int(len(recent)),
        )
    return pd.DataFrame.from_dict(rows, orient="index", columns=WIKI_FEATURES)


def training_frame(films: pd.DataFrame, model: str, wiki=None, collections=None) -> tuple[pd.DataFrame, pd.Series]:
    """Features and log target for every film with a 7-day figure."""
    horizon = HORIZONS[model]
    have = films.dropna(subset=[TARGET])
    X = build_features(have, history=films, horizon_days=horizon,
                       wiki=wiki if model == "v2-late" else None, collections=collections)
    cols = BASE_FEATURES + (WIKI_FEATURES if model == "v2-late" else [])
    return X[cols], pd.Series(_log(have[TARGET]), index=have.index, name="y")
