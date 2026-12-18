"""Parsers for Box Office Mojo pages, checked on small hand-written pages."""

from boxoffice.ingest.bom import parse_release_page, parse_year_table, release_record

YEAR_HTML = """
<table><tr><th>Rank</th><th>Release</th><th>Genre</th><th>Budget</th><th>Running Time</th>
<th>Gross</th><th>Max Th</th><th>Opening</th><th>% of Total</th><th>Open Th</th><th>Open</th>
<th>Close</th><th>Distributor</th><th>Estimated</th></tr>
<tr><td>1</td><td><a href="/release/rl111/?ref_=x">Wide Film</a></td><td>-</td><td>-</td><td>-</td>
<td>$100,000,000</td><td>4,000</td><td>$40,000,000</td><td>40%</td><td>3,900</td><td>Jun 14</td>
<td>-</td><td>Studio A</td><td>false</td></tr>
<tr><td>2</td><td><a href="/release/rl222/">Small Film</a></td><td>-</td><td>-</td><td>-</td>
<td>$1,000,000</td><td>300</td><td>$200,000</td><td>20%</td><td>4</td><td>Jun 21</td>
<td>-</td><td>Studio B</td><td>false</td></tr>
</table>"""


def _release_html(days: int, heading: str = "Original Release - Domestic") -> str:
    rows = "".join(
        f"<tr><td>Fri Jun {12 + d}</td><td>1</td><td>${1000 * d:,}</td><td>-</td><td>-</td><td>3,800</td>"
        f"<td>-</td><td>-</td><td>{d}</td></tr>"
        for d in range(1, days + 1)
    )
    return f"""
<h1>Wide Film(2025)</h1>
<a href="/title/tt0000001/?ref_=x">t</a>
<h2 class="mojo-release-area-heading">{heading}</h2>
<div class="mojo-performance-summary-table">Domestic <span class="money">$100,000,000</span>
Widest release: 4,000 theaters Opening Weekend <span class="money">$40,000,000</span> 3,900 theaters
<a href="/date/2025-06-13/">Fri Jun 13, 2025</a>
Distributor: <span class="mojo-area-banner-distributor">Studio A</span></div>
<table><tr><th>Date</th><th>Rank</th><th>Daily</th><th>%± YD</th><th>%± LW</th><th>Theaters</th>
<th>Avg</th><th>To Date</th><th>Day #</th></tr>{rows}</table>"""


def test_year_table():
    rows = parse_year_table(YEAR_HTML, 2025)
    assert [r["release_id"] for r in rows] == ["rl111", "rl222"]
    assert rows[0]["list_opening_theaters"] == 3900
    assert rows[1]["list_distributor"] == "Studio B"


def test_release_page_and_target():
    info, daily = parse_release_page(_release_html(10), "rl111")
    assert info["imdb_id"] == "tt0000001"
    assert info["title"] == "Wide Film"
    assert info["is_original_release"]
    assert info["us_release_date"] == "2025-06-13"
    assert info["distributor"] == "Studio A"
    assert info["opening_weekend_theaters"] == 3900
    rec = release_record(info, daily, pull_date="2025-06-30")
    assert rec["target_dom_7day"] == sum(1000 * d for d in range(1, 8))
    assert rec["target_dom_3day"] == 6000
    assert rec["opening_day_theaters"] == 3800
    assert rec["lifetime_complete"] is False


def test_incomplete_week_has_no_target():
    info, daily = parse_release_page(_release_html(5), "rl111")
    assert release_record(info, daily, pull_date="2025-06-18")["target_dom_7day"] is None


def test_rerelease_is_flagged():
    info, _ = parse_release_page(_release_html(3, "2012 Re-release - Domestic"), "rl111")
    assert info["release_name"] == "2012 Re-release"
    assert not info["is_original_release"]


def test_opening_is_first_reported_day():
    """Listed date Jun 9 (an early event), first gross Jun 13: day 1 is Jun 13."""
    html = _release_html(10).replace("/date/2025-06-13/", "/date/2025-06-09/")
    info, daily = parse_release_page(html, "rl111")
    rec = release_record(info, daily, pull_date="2025-08-30")
    assert rec["bom_listed_date"] == "2025-06-09"
    assert rec["us_release_date"] == "2025-06-13"
    assert rec["target_dom_7day"] == sum(1000 * d for d in range(1, 8))


def test_weekend_only_reporting_has_no_target():
    html = _release_html(10)
    for d in (4, 5, 6):  # drop Mon to Wed
        html = html.replace(f"<tr><td>Fri Jun {12 + d}</td>", "<tr><td>REMOVED</td>", 1)
    info, daily = parse_release_page(html, "rl111")
    rec = release_record(info, daily, pull_date="2025-08-30")
    assert rec["target_dom_3day"] == 6000
    assert rec["target_dom_7day"] is None


def test_weekend_table_keeps_new_releases_only():
    from boxoffice.ingest.bom import parse_weekend_table

    html = """<table><tr><th>Rank</th><th>LW</th><th>Release</th><th>Gross</th><th>%± LW</th>
    <th>Theaters</th><th>Change</th><th>Average</th><th>Total Gross</th><th>Weeks</th><th>Distributor</th>
    <th>New This Week</th><th>Estimated</th></tr>
    <tr><td>1</td><td>-</td><td><a href="/release/rl9/">New</a></td><td>$1</td><td>-</td><td>3,523</td>
    <td>-</td><td>-</td><td>$1</td><td>1</td><td>WB</td><td>true</td><td>false</td></tr>
    <tr><td>2</td><td>1</td><td><a href="/release/rl8/">Old</a></td><td>$1</td><td>-</td><td>3,960</td>
    <td>-</td><td>-</td><td>$1</td><td>3</td><td>Disney</td><td>false</td><td>false</td></tr></table>"""
    rows = parse_weekend_table(html, 2025)
    assert [r["release_id"] for r in rows] == ["rl9"]
    assert rows[0]["list_opening_theaters"] == 3523
