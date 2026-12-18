"""Monthly US CPI (CPIAUCSL) from FRED, for constant-dollar figures (fix P3)."""

from __future__ import annotations

import io
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from .http import DEFAULT_RAW_ROOT

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL"


def load(raw_root: Path | str = DEFAULT_RAW_ROOT, pull_date: str | None = None) -> pd.Series:
    """CPI indexed by month start (Timestamp)."""
    pull_date = pull_date or date.today().isoformat()
    path = Path(raw_root) / "fred" / pull_date / "CPIAUCSL.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(URL, timeout=60)
        r.raise_for_status()
        path.write_text(r.text, encoding="utf-8")
    df = pd.read_csv(io.StringIO(path.read_text(encoding="utf-8")))
    df.columns = ["month", "cpi"]
    df["month"] = pd.to_datetime(df["month"])
    df["cpi"] = pd.to_numeric(df["cpi"], errors="coerce")
    return df.dropna().set_index("month")["cpi"]


def to_constant_dollars(amount: pd.Series, when: pd.Series, cpi: pd.Series) -> pd.Series:
    """Express ``amount`` in dollars of the latest CPI month, keyed on release month.

    Months after the last CPI reading use the last reading.
    """
    month = pd.to_datetime(when).dt.to_period("M").dt.to_timestamp()
    month = month.where(month <= cpi.index.max(), cpi.index.max())
    factor = cpi.iloc[-1] / month.map(cpi)
    return amount * factor.to_numpy()
