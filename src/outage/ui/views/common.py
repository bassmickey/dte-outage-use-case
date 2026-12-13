"""Page setup shared by every Streamlit page: config, CSS, banners, footer, basemap, data guard.

The page files in ``app/`` call :func:`setup_page` and then the view's ``render()``. Nothing here
draws data; it only decides how a page starts, ends and degrades when a table is missing.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import streamlit as st

from outage.config import Config, load_config
from outage.contracts import APP_FILES
from outage.ui import data as ui_data
from outage.ui.charts import pretty_feature
from outage.ui.format import (
    BANNER_SYNTHETIC,
    CSS,
    FOOTER,
    banner_html,
    footer_html,
    kpi_card,
)
from outage.ui.maps import resolve_map_style

APP_NAME = "Michigan Outage Outlook"
PLAIN_MAP_KEY = "plain_map"
PLAIN_MAP_LABEL = "Basemap tiles blocked? Use plain background"
NO_DATA_MESSAGE = (
    "No app data yet. Run `python -m outage app-data` to build the tables these pages read."
)
DEFAULT_MAP_STYLE = "carto-darkmatter"
DEFAULT_FALLBACK_STYLE = "white-bg"
DEFAULT_MAX_FRAMES = 168


@st.cache_resource(show_spinner=False)
def app_config() -> Config:
    """Settings loaded once per process (``config/settings.yaml`` and ``synthetic.yaml``)."""
    return load_config()


def setup_page(title: str) -> None:
    """Set the browser tab title and wide layout, then inject the shared CSS."""
    st.set_page_config(page_title=f"{title} · {APP_NAME}", layout="wide", page_icon="⚡")
    st.markdown(CSS, unsafe_allow_html=True)


def synthetic_banner() -> None:
    """Amber banner that flags the synthetic circuit, single-outage and AMI content."""
    st.markdown(banner_html(BANNER_SYNTHETIC), unsafe_allow_html=True)


def footer() -> None:
    """Muted source line at the bottom of a page."""
    st.markdown(footer_html(FOOTER), unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "") -> None:
    """One KPI card (HTML, so the value text is available to tests and screen readers)."""
    st.markdown(kpi_card(label, value, sub), unsafe_allow_html=True)


def not_available(what: str) -> None:
    """Info box for a block whose data is missing from the app tables or metrics."""
    st.info(f"{what} not available yet.")


def map_style() -> str:
    """The configured basemap, or the plain fallback when the sidebar checkbox is ticked.

    Call it once per page run: it adds one sidebar checkbox.
    """
    cfg = app_config()
    plain = st.sidebar.checkbox(PLAIN_MAP_LABEL, key=PLAIN_MAP_KEY)
    return resolve_map_style(
        str(cfg.get("app.map_style", DEFAULT_MAP_STYLE)),
        str(cfg.get("app.fallback_map_style", DEFAULT_FALLBACK_STYLE)),
        tiles_ok=not plain,
    )


def max_frames() -> int:
    """Largest number of hourly frames an animated map may hold (``app.max_frames``)."""
    return int(app_config().get("app.max_frames", DEFAULT_MAX_FRAMES))


def data_stamp() -> int:
    """Newest modification time of the app tables; part of the cache key so a rebuild shows."""
    folder = ui_data.app_dir()
    stamps = [
        (folder / name).stat().st_mtime_ns
        for name in APP_FILES.values()
        if (folder / name).is_file()
    ]
    return max(stamps, default=0)


def no_data_notice() -> bool:
    """Show the run-app-data notice when county tables are missing. True when present."""
    if ui_data.has_data():
        return True
    st.info(NO_DATA_MESSAGE)
    return False


def no_data_stop() -> None:
    """Like :func:`no_data_notice`, but also end the run (after the footer) when data is missing."""
    if no_data_notice():
        return
    footer()
    st.stop()


def driver_text(values: Iterable[Any]) -> str:
    """Driver names as plain words, joined with ", ". Blank and missing entries are skipped."""
    return ", ".join(pretty_feature(str(v)) for v in values if isinstance(v, str) and v)
