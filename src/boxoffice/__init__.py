"""Box office revenue prediction, v2.

Forecasts a film's 7-day US domestic gross from information available on a
chosen forecast date (``as_of``). Theater counts, the film's own box office
and anything measured after release are never used as features.

Layout:
    ingest    fetch raw data from TMDB, Box Office Mojo and Wikipedia
    clean     turn raw pulls into one validated table of films
    features  build the feature matrix as it stood on ``as_of``
    model     train, backtest and save the quantile models
    app       Streamlit front end
"""

__version__ = "2.0.0.dev0"
