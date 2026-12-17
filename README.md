# Box Office Revenue Prediction (v2, in progress)

Forecasts a film's 7-day US domestic gross before release, **without the
opening theater count**. A studio needs the forecast in order to choose a
theater count, so the count cannot be an input.

v2 is being rebuilt on this branch. Nothing here produces forecasts yet.

## Where v1 is

The original course project (a single notebook trained with opening theaters)
is kept intact:

- in [`v1/`](v1/) on this branch, with its README, postmortem and data dictionary
- on the frozen `v1` branch
- at the tags `v1.0-as-submitted` (original submission) and `v1.1-remediated`
  (after the leakage and reproducibility fixes)

## Layout

```
src/boxoffice/
  ingest/    fetch TMDB, Box Office Mojo and Wikipedia data
  clean.py   validated film table
  features.py  feature matrix as of a forecast date
  model.py   quantile models and rolling backtest
  app/       Streamlit front end
tests/       leakage guard and data checks
data/        raw pulls and processed films (raw pulls are not committed)
reports/     backtest and data-change reports
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; use source .venv/bin/activate elsewhere
pip install -e ".[dev]"       # add ,model and ,app for training and the front end
pytest
```

Ingestion reads the TMDB key from the `TMDB_API_KEY` environment variable.
Copy `.env.example` to `.env` for local use. Never commit a key.

## Status

| Step | Work | State |
|---|---|---|
| 1 | Archive v1 into `v1/`, tag and branch | done |
| 2 | Package, tests, `pyproject.toml` | done |
| 3 | Re-scrape every year, population from the box office | next |
| 4 | Feature builder with `as_of`, leakage test | |
| 5 | Backtest harness and baselines | |
| 6 | Model tournament | |
| 7 | Streamlit app | |
| 8 | Merge v2 into main | |

## License

MIT, see [LICENSE](LICENSE).
