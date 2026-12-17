"""Data ingestion (step 3 of the rebuild).

The population comes from the yearly domestic release lists: every film that
opened in 600 or more theaters, 2002 onward. Each film is keyed on its IMDb
ID, TMDB ID and the box-office release ID of its original run. Raw responses
are saved under ``data/raw/<source>/<pull date>/`` so a build can be repeated
without fetching again.
"""
