"""Page views for the Streamlit app: one module per page, each exposing ``render()``.

The entry script ``app/Home.py`` sets up the page and shows the top navigation bar; the thin
files in ``app/sections/`` call these modules. Shared setup lives in :mod:`outage.ui.views.common`.
"""
