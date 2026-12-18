"""Box office forecast: Forecast, What moves it, Track record.

Run locally:  streamlit run src/boxoffice/app/streamlit_app.py
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from boxoffice import features as F  # noqa: E402
from boxoffice import model as M  # noqa: E402
from boxoffice.app import support as S  # noqa: E402

st.set_page_config(page_title="Box office forecast", page_icon="🎬", layout="wide")

BLUE, BLUE_SOFT, GRAY = "#257de0", "#cfe2f8", "#8a8a8a"

st.markdown(
    """
<style>
.block-container {padding-top: 2.2rem; max-width: 1180px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.hero {font-size: 3.1rem; font-weight: 700; line-height: 1.05; margin: 0;}
.hero-sub {color: #666; font-size: 1.05rem; margin-top: .35rem;}
.range {font-size: 1.25rem; margin-top: .9rem;}
.muted {color: #666; font-size: .92rem;}
.card {border: 1px solid #e6e6e3; border-radius: 14px; padding: 1.2rem 1.4rem; background: #fff;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def _data():
    return S.load_everything(ROOT)


def _money(x: float) -> str:
    return f"${x / 1e6:,.1f}M" if x < 1e9 else f"${x / 1e9:,.2f}B"


# --------------------------------------------------------------- forecast

def page_forecast():
    d = _data()
    st.title("Forecast a film's first week")
    st.markdown(
        '<p class="muted">Seven-day US domestic gross, forecast before release from what is known on the '
        "forecast date. Theater counts are not used: a studio sets those after it has a forecast.</p>",
        unsafe_allow_html=True,
    )

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        source = st.radio("Film", ["Search TMDB", "Pick a past release"], horizontal=True,
                          label_visibility="collapsed")
        base = None
        if source == "Search TMDB":
            q = st.text_input("Title", placeholder="e.g. Avengers: Doomsday")
            if q:
                hits = S.search_tmdb(q)
                if hits.empty:
                    st.info("No match on TMDB.")
                else:
                    choice = st.selectbox("Match", hits.index, format_func=lambda i: hits.at[i, "label"])
                    base = S.film_from_tmdb(int(hits.at[choice, "id"]), d)
        else:
            films = d.films.sort_values("release_date", ascending=False)
            pick = st.selectbox("Released film", films.index,
                                format_func=lambda i: f"{films.at[i, 'title']} ({films.at[i, 'release_date']:%Y})")
            base = films.loc[pick].to_dict()

        if base is None:
            st.stop()

        default_release = pd.Timestamp(base.get("release_date") or date.today() + timedelta(days=120)).date()
        release = st.date_input("US release date", value=default_release)
        dists = d.distributors
        cur = base.get("distributor")
        dist = st.selectbox("Distributor", dists, index=dists.index(cur) if cur in dists else dists.index("Other"))
        b0 = base.get("production_budget_raw_adj") or base.get("budget_tmdb") or 0
        budget = st.number_input("Budget, $M (0 if unknown)", min_value=0.0, value=round(float(b0) / 1e6, 1),
                                 step=5.0)
        default_asof = min(date.today(), release - timedelta(days=1))
        as_of = st.date_input("Forecast date", value=default_asof, max_value=release - timedelta(days=1),
                              help="Only information available on this date is used.")

    row = S.make_row(base, release, None if dist == "Other" else dist, budget * 1e6 if budget else None)
    res = S.forecast(row, pd.Timestamp(as_of), d)
    st.session_state["last"] = {"row": row, "as_of": pd.Timestamp(as_of), "res": res}

    with right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(f"**{row['title']}** · {release:%a %d %b %Y} · {dist}")
        st.markdown(f'<p class="hero">{_money(res["q50"])}</p>'
                    f'<p class="hero-sub">median forecast, first 7 days</p>', unsafe_allow_html=True)
        st.markdown(f'<p class="range">80% range: <b>{_money(res["q10"])}</b> to <b>{_money(res["q90"])}</b></p>',
                    unsafe_allow_html=True)
        st.markdown(f'<p class="muted">Model {res["model"]} ({res["horizon"]} days before release). '
                    f'{res["note"]}</p>', unsafe_allow_html=True)
        actual = base.get(F.TARGET)
        if actual and pd.notna(actual) and pd.Timestamp(release) < pd.Timestamp.today():
            st.markdown(f'<p class="muted">Actual: <b>{_money(actual)}</b> (constant dollars)</p>',
                        unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.subheader("Most similar past films")
        st.dataframe(res["similar"], hide_index=True, use_container_width=True,
                     column_config={"7-day gross": st.column_config.NumberColumn(format="$%.1fM")})


# ---------------------------------------------------------- what moves it

def page_drivers():
    d = _data()
    st.title("What moves the forecast")
    last = st.session_state.get("last")
    if not last:
        st.info("Make a forecast first.")
        st.stop()
    row, as_of, res = last["row"], last["as_of"], last["res"]
    st.markdown(f"**{row['title']}**: median {_money(res['q50'])}")

    contrib = res["contrib"]
    top = contrib.abs().sort_values(ascending=False).head(12).index
    c = pd.DataFrame({"feature": [S.label(f) for f in top], "effect": [float(np.expm1(contrib[f]) * 100) for f in top]})
    c["direction"] = np.where(c["effect"] >= 0, "raises", "lowers")
    chart = (
        alt.Chart(c)
        .mark_bar(cornerRadiusEnd=4, height=16)
        .encode(
            x=alt.X("effect:Q", title="Effect on the median forecast (%)"),
            y=alt.Y("feature:N", sort=None, title=None),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["raises", "lowers"], range=[BLUE, "#f47230"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("feature:N"), alt.Tooltip("effect:Q", format="+.1f", title="% change")],
        )
        .properties(height=34 * len(c))
    )
    st.altair_chart(chart, use_container_width=True)
    st.caption("Each bar is that feature's contribution against an average film, read from the median model.")

    st.subheader("What if")
    a, b = st.columns(2)
    with a:
        shift = st.slider("Move the release date (weeks)", -12, 12, 0)
    with b:
        cur = (row.get("production_budget_raw_adj") or 0) / 1e6
        bud = st.slider("Budget, $M", 0, 400, int(cur) if cur else 0, step=5)
    alt_row = dict(row)
    alt_row["release_date"] = pd.Timestamp(row["release_date"]) + pd.Timedelta(weeks=shift)
    alt_row["production_budget_raw_adj"] = bud * 1e6 if bud else None
    alt_asof = min(as_of, alt_row["release_date"] - pd.Timedelta(days=1))
    r2 = S.forecast(alt_row, alt_asof, d)
    delta = r2["q50"] / res["q50"] - 1
    st.metric("Median forecast", _money(r2["q50"]), f"{delta:+.0%} against the base case")
    st.caption(f"80% range {_money(r2['q10'])} to {_money(r2['q90'])}. Release {alt_row['release_date']:%d %b %Y}.")


# ------------------------------------------------------------ track record

def page_track():
    d = _data()
    st.title("Track record")
    st.markdown('<p class="muted">Every film from 2017 on was forecast by a model trained only on films released '
                "before that year. Nothing here was seen in training.</p>", unsafe_allow_html=True)
    model = st.radio("Model", list(d.backtest), horizontal=True,
                     format_func=lambda m: f"{m} ({F.HORIZONS[m]} days out)")
    p = d.backtest[model].copy()
    years = sorted(p["test_year"].unique())
    yr = st.select_slider("Test years", options=years, value=(years[0], years[-1]))
    p = p[(p["test_year"] >= yr[0]) & (p["test_year"] <= yr[1])]
    p["actual"] = np.expm1(p["y"]) / 1e6
    p["forecast"] = np.expm1(p["q50"]) / 1e6
    p["inside"] = np.where((p["y"] >= p["q10"]) & (p["y"] <= p["q90"]), "inside 80% range", "outside")
    met = M.metrics(p["y"], p[["q10", "q50", "q90"]])
    k = st.columns(4)
    k[0].metric("Films", f"{met['films']:,}")
    k[1].metric("Median error", f"{met['median_ape']:.0%}")
    k[2].metric("Within 25%", f"{met['share_within_25pct']:.0%}")
    k[3].metric("Inside 80% range", f"{met['coverage_10_90']:.0%}")

    lim = [max(0.3, float(min(p["actual"].min(), p["forecast"].min()))), float(max(p["actual"].max(), p["forecast"].max())) * 1.2]
    diag = alt.Chart(pd.DataFrame({"x": lim, "y": lim})).mark_line(color=GRAY, strokeDash=[4, 4], strokeWidth=1).encode(x="x:Q", y="y:Q")
    pts = (
        alt.Chart(p)
        .mark_circle(size=64, opacity=0.75, stroke="white", strokeWidth=1)
        .encode(
            x=alt.X("forecast:Q", scale=alt.Scale(type="log", domain=lim), title="Forecast, $M (log)"),
            y=alt.Y("actual:Q", scale=alt.Scale(type="log", domain=lim), title="Actual, $M (log)"),
            color=alt.Color("inside:N", scale=alt.Scale(domain=["inside 80% range", "outside"], range=[BLUE, "#f47230"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["title:N", alt.Tooltip("release_date:T", format="%d %b %Y"),
                     alt.Tooltip("forecast:Q", format="$,.1f"), alt.Tooltip("actual:Q", format="$,.1f")],
        )
    )
    st.altair_chart((diag + pts).properties(height=520).interactive(), use_container_width=True)

    by = (p.groupby("test_year").apply(lambda g: pd.Series(M.metrics(g["y"], g[["q10", "q50", "q90"]])), include_groups=False)
          .reset_index())
    st.dataframe(
        by[["test_year", "films", "median_ape", "share_within_25pct", "coverage_10_90"]].rename(columns={
            "test_year": "Year", "films": "Films", "median_ape": "Median error",
            "share_within_25pct": "Within 25%", "coverage_10_90": "Inside 80% range"}),
        hide_index=True, use_container_width=True,
        column_config={c: st.column_config.NumberColumn(format="percent") for c in
                       ["Median error", "Within 25%", "Inside 80% range"]},
    )
    with st.expander("Every film in the table"):
        st.dataframe(p[["title", "release_date", "forecast", "actual", "inside"]].sort_values("release_date"),
                     hide_index=True, use_container_width=True)


nav = st.navigation([
    st.Page(page_forecast, title="Forecast", icon="🎯", default=True),
    st.Page(page_drivers, title="What moves it", icon="📊", url_path="drivers"),
    st.Page(page_track, title="Track record", icon="📈", url_path="track-record"),
])
nav.run()
