"""TMDB client: details, credits, collection, keywords and US release dates."""

from __future__ import annotations

import os

API_KEY_ENV = "TMDB_API_KEY"
BASE_URL = "https://api.themoviedb.org/3"


def get_api_key() -> str:
    """Return the TMDB API key from the environment.

    The key is never written in code, notebooks or committed files. Set it in
    your shell or in a local ``.env`` file, which git ignores.
    """
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key:
        raise RuntimeError(
            f"{API_KEY_ENV} is not set. Create a key at "
            "https://www.themoviedb.org/settings/api and export it as "
            f"{API_KEY_ENV} before running ingestion."
        )
    return key
