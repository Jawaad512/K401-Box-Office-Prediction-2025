"""Box Office Mojo: the film population and per-release box office.

The population is every domestic release that opened in 600 or more theaters
(fix L5: it comes from the box office, not from TMDB popularity). Each year's
list is read twice, sorted by opening theaters and by gross, so no wide release
is lost to the 200-row page limit.

Each release is then read from its own page, which gives the IMDb ID, the
release name (original release or re-release, fix D3), the US release date, the
distributor, and the daily table with opening-day theaters (fix D6).

Run:  python -m boxoffice.ingest.bom --years 2002-2026
"""

from __future__ import annotations

import argparse
import re
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

from .http import DEFAULT_RAW_ROOT, CachedFetcher

BASE = "https://www.boxofficemojo.com"
MIN_OPENING_THEATERS = 600
YEAR_SORTS = ("openingNumTheaters", "grossToDate")


def _num(text: str | None) -> float | None:
    if text is None:
        return None
    digits = re.sub(r"[^\d.]", "", text)
    return float(digits) if digits else None


def _release_id(href: str) -> str | None:
    m = re.search(r"/release/(rl\d+)", href or "")
    return m.group(1) if m else None


# --------------------------------------------------------------------- year

def parse_year_table(html: str, year: int) -> list[dict]:
    """Rows of a ``/year/<year>/?grossesOption=totalGrosses`` page."""
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if table is None:
        return []
    header = [th.get_text(strip=True) for th in table.find("tr").find_all("th")]
    idx = {name: i for i, name in enumerate(header)}
    needed = ("Release", "Gross", "Max Th", "Opening", "Open Th", "Open", "Distributor")
    missing = [n for n in needed if n not in idx]
    if missing:
        raise ValueError(f"Year {year} table is missing columns {missing}; header was {header}")

    rows = []
    for tr in table.find_all("tr")[1:]:
        tds = tr.find_all("td")
        if len(tds) < len(header):
            continue
        link = tds[idx["Release"]].find("a")
        rid = _release_id(link["href"]) if link else None
        if rid is None:
            continue
        rows.append(
            {
                "release_id": rid,
                "title": tds[idx["Release"]].get_text(strip=True),
                "list_year": year,
                "list_gross": _num(tds[idx["Gross"]].get_text()),
                "list_max_theaters": _num(tds[idx["Max Th"]].get_text()),
                "list_opening_weekend": _num(tds[idx["Opening"]].get_text()),
                "list_opening_theaters": _num(tds[idx["Open Th"]].get_text()),
                "list_open_date": tds[idx["Open"]].get_text(strip=True),
                "list_distributor": tds[idx["Distributor"]].get_text(strip=True) or None,
            }
        )
    return rows


def parse_weekend_table(html: str, year: int) -> list[dict]:
    """New releases (week 1) from a ``/weekend/<year>W<nn>/`` chart."""
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if table is None:
        return []
    header = [th.get_text(strip=True) for th in table.find("tr").find_all("th")]
    idx = {name: i for i, name in enumerate(header)}
    if not {"Release", "Theaters", "Weeks", "Distributor"} <= set(idx):
        return []
    rows = []
    for tr in table.find_all("tr")[1:]:
        tds = tr.find_all("td")
        if len(tds) < len(header) or tds[idx["Weeks"]].get_text(strip=True) != "1":
            continue
        link = tds[idx["Release"]].find("a")
        rid = _release_id(link["href"]) if link else None
        if rid:
            rows.append({
                "release_id": rid,
                "title": tds[idx["Release"]].get_text(strip=True),
                "list_year": year,
                "list_opening_theaters": _num(tds[idx["Theaters"]].get_text()),
                "list_distributor": tds[idx["Distributor"]].get_text(strip=True) or None,
            })
    return rows


def fetch_weekends(fetcher: CachedFetcher, year: int) -> pd.DataFrame:
    rows = []
    for week in range(1, 54):
        html = fetcher.get(f"{BASE}/weekend/{year}W{week:02d}/", key=f"weekend_{year}W{week:02d}.html")
        if html:
            rows.extend(parse_weekend_table(html, year))
    return pd.DataFrame(rows)


# A year page shows at most 200 rows. When the 200th film by opening theaters
# still opened this wide, the list is truncated and the weekend charts fill it.
TRUNCATION_CHECK = 450


def fetch_year(fetcher: CachedFetcher, year: int) -> pd.DataFrame:
    frames = []
    for sort in YEAR_SORTS:
        html = fetcher.get(
            f"{BASE}/year/{year}/",
            key=f"year_{year}_{sort}.html",
            params={"grossesOption": "totalGrosses", "sort": sort},
        )
        frames.append(pd.DataFrame(parse_year_table(html or "", year)))
    by_opening = frames[0]
    if len(by_opening) >= 200 and by_opening["list_opening_theaters"].fillna(0).min() >= TRUNCATION_CHECK:
        frames.append(fetch_weekends(fetcher, year))
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        return df
    return df.drop_duplicates("release_id").reset_index(drop=True)


# ------------------------------------------------------------------ release

def parse_release_page(html: str, release_id: str) -> tuple[dict, pd.DataFrame]:
    """Summary fields and the daily table of a ``/release/<id>/`` page."""
    soup = BeautifulSoup(html, "html.parser")
    info: dict = {"release_id": release_id}

    title_link = next((a for a in soup.find_all("a") if re.match(r"^/title/tt\d+/", a.get("href", ""))), None)
    info["imdb_id"] = re.search(r"(tt\d+)", title_link["href"]).group(1) if title_link else None

    heading = soup.find("h2", class_="mojo-release-area-heading")
    name = heading.get_text(strip=True) if heading else ""
    info["release_name"] = re.sub(r"\s*-\s*Domestic$", "", name)
    info["is_original_release"] = info["release_name"].lower().startswith("original release")

    h1 = soup.find("h1")
    info["title"] = re.sub(r"\(\d{4}\)$", "", h1.get_text(strip=True)).strip() if h1 else None

    date_link = soup.find("a", href=re.compile(r"^/date/\d{4}-\d{2}-\d{2}/"))
    info["us_release_date"] = (
        re.search(r"(\d{4}-\d{2}-\d{2})", date_link["href"]).group(1) if date_link else None
    )
    dist = soup.find("span", class_="mojo-area-banner-distributor")
    info["distributor"] = dist.get_text(strip=True) if dist else None

    # Banner values: domestic gross, widest release, opening weekend.
    banner = soup.find("div", class_="mojo-performance-summary-table") or soup
    text = banner.get_text(" ", strip=True)
    money = [_num(s.get_text()) for s in banner.find_all("span", class_="money")]
    info["dom_gross"] = money[0] if money else None
    m = re.search(r"Opening Weekend\s*\$([\d,]+)\s*([\d,]+)\s*theaters", text)
    info["opening_weekend"] = _num(m.group(1)) if m else None
    info["opening_weekend_theaters"] = _num(m.group(2)) if m else None
    m = re.search(r"Widest release:?\s*([\d,]+)\s*theaters", text)
    info["widest_theaters"] = _num(m.group(1)) if m else None

    daily = _parse_daily(soup)
    return info, daily


def _parse_daily(soup: BeautifulSoup) -> pd.DataFrame:
    for table in soup.find_all("table"):
        first = table.find("tr")
        header = [th.get_text(strip=True) for th in first.find_all("th")] if first else []
        if "Daily" in header and "Theaters" in header and "Day #" in header:
            idx = {n: i for i, n in enumerate(header)}
            rows = []
            for tr in table.find_all("tr")[1:]:
                tds = [td.get_text(strip=True) for td in tr.find_all("td")]
                if len(tds) < len(header):
                    continue
                rows.append(
                    {
                        "day": _num(tds[idx["Day #"]]),
                        "date_text": tds[idx["Date"]],
                        "rank": _num(tds[idx["Rank"]]),
                        "gross": _num(tds[idx["Daily"]]),
                        "theaters": _num(tds[idx["Theaters"]]),
                        "to_date": _num(tds[idx["To Date"]]),
                    }
                )
            return pd.DataFrame(rows)
    return pd.DataFrame(columns=["day", "date_text", "rank", "gross", "theaters", "to_date"])


def _daily_dates(daily: pd.DataFrame, release_date: str | None) -> pd.Series:
    """Turn 'Fri Jun 14' (sometimes with a holiday name appended) into dates.

    The year comes from the release date and rolls over at New Year.
    """
    if release_date is None or daily.empty:
        return pd.Series(pd.NaT, index=daily.index)
    start = pd.Timestamp(release_date)
    out = []
    for text in daily["date_text"]:
        m = re.search(r"([A-Z][a-z]{2})\s+(\d{1,2})", str(text)[3:])
        if not m:
            out.append(pd.NaT)
            continue
        d = pd.to_datetime(f"{m.group(1)} {m.group(2)} {start.year}", format="%b %d %Y", errors="coerce")
        if pd.notna(d) and d < start - pd.Timedelta(days=60):
            d = d.replace(year=start.year + 1)
        out.append(d)
    return pd.Series(out, index=daily.index)


def release_record(info: dict, daily: pd.DataFrame, pull_date: str) -> dict:
    """Flatten one release into a row: days 1 to 7 and the 7-day target.

    Day 1 is the first day with reported gross. Box Office Mojo sometimes
    dates a release from an early event days before the real opening (for
    example a Monday fan screening with no daily figure); the opening is then
    the first reported day, and ``bom_listed_date`` keeps the listed date.
    The 7-day target needs all seven calendar days from day 1. Films reported
    on weekends only get no target.
    """
    rec = dict(info)
    rec["bom_listed_date"] = info.get("us_release_date")
    d = daily.copy()
    d["date"] = _daily_dates(d, info.get("us_release_date"))
    d = d.dropna(subset=["date", "gross"]).sort_values("date")
    if not d.empty:
        first = d["date"].iloc[0]
        rec["us_release_date"] = first.date().isoformat()
        offset = (d["date"] - first).dt.days + 1
        d = d.assign(k=offset).drop_duplicates("k").set_index("k")
    for k in range(1, 8):
        present = not d.empty and k in d.index
        rec[f"rev_day_{k}"] = float(d.at[k, "gross"]) if present else None
        rec[f"theaters_day_{k}"] = float(d.at[k, "theaters"]) if present and pd.notna(d.at[k, "theaters"]) else None
    first7 = [rec[f"rev_day_{k}"] for k in range(1, 8)]
    rec["days_reported"] = int(len(d))
    rec["target_dom_7day"] = float(sum(first7)) if all(v is not None for v in first7) else None
    rec["target_dom_3day"] = float(sum(first7[:3])) if all(v is not None for v in first7[:3]) else None
    rec["opening_day_theaters"] = rec["theaters_day_1"]
    rec["lifetime_captured"] = pull_date
    if rec.get("us_release_date"):
        age = (date.fromisoformat(pull_date) - date.fromisoformat(rec["us_release_date"])).days
        rec["lifetime_complete"] = age >= 120
    else:
        rec["lifetime_complete"] = None
    return rec


# --------------------------------------------------------------- population

def build(years: list[int], raw_root: Path | str = DEFAULT_RAW_ROOT, pull_date: str | None = None,
          min_opening_theaters: int = MIN_OPENING_THEATERS, log=print) -> pd.DataFrame:
    fetcher = CachedFetcher("bom", raw_root=raw_root, pull_date=pull_date)
    lists = []
    for y in years:
        df = fetch_year(fetcher, y)
        log(f"{y}: {len(df)} releases listed, "
            f"{int((df['list_opening_theaters'] >= min_opening_theaters).sum()) if len(df) else 0} wide")
        lists.append(df)
    listed = pd.concat(lists, ignore_index=True)
    wide = listed[listed["list_opening_theaters"] >= min_opening_theaters].drop_duplicates("release_id")

    records = []
    for i, row in enumerate(wide.itertuples(index=False), 1):
        html = fetcher.get(f"{BASE}/release/{row.release_id}/", key=f"release_{row.release_id}.html")
        if html is None:
            log(f"  missing page {row.release_id} ({row.title})")
            continue
        info, daily = parse_release_page(html, row.release_id)
        rec = release_record(info, daily, fetcher.pull_date)
        rec.update({k: getattr(row, k) for k in wide.columns if k.startswith("list_")})
        records.append(rec)
        if i % 100 == 0:
            log(f"  {i}/{len(wide)} release pages")
    out = pd.DataFrame(records)
    out["pull_date"] = fetcher.pull_date
    return out


def _parse_years(spec: str) -> list[int]:
    years: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        years.extend(range(int(a), int(b or a) + 1))
    return years


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--years", default=f"2002-{datetime.now().year}")
    p.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT))
    p.add_argument("--pull-date", default=None, help="Reuse an earlier pull's cache (YYYY-MM-DD)")
    p.add_argument("--out", default="data/interim/bom_releases.parquet")
    a = p.parse_args(argv)
    df = build(_parse_years(a.years), raw_root=a.raw_root, pull_date=a.pull_date)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"Wrote {len(df)} releases to {a.out}")


if __name__ == "__main__":
    main()
