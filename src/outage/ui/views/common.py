"""Page setup shared by every page: config, CSS, the top navigation bar, banners, footer, basemap
and the data guard.

``app/Home.py`` is the only entry script. It calls :func:`setup_page` once and then
:func:`top_navigation`, which shows the bar and runs the page the visitor picked. Each page
script in ``app/sections/`` calls its view's ``render()``. Nothing here draws data; it only
decides how a page starts, ends and degrades when a table is missing.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st

from outage.config import REPO_ROOT, Config, load_config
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
SECTIONS_DIR = REPO_ROOT / "app" / "sections"
NAV_POSITION = "top"
DISPLAY_LABEL = "Display"
MODEL_DOC = "docs/MODEL_PERFORMANCE.md"  # generated model report, see outage.report
PLAIN_MAP_KEY = "plain_map"
PLAIN_MAP_LABEL = "Basemap tiles blocked? Use plain background"
NO_DATA_MESSAGE = (
    "No app data yet. Run `python -m outage app-data` to build the tables these pages read."
)
DEFAULT_MAP_STYLE = "carto-darkmatter"
DEFAULT_FALLBACK_STYLE = "white-bg"
DEFAULT_MAX_FRAMES = 168


@dataclass(frozen=True)
class PageSpec:
    """One entry of the top navigation bar."""

    script: str  # file name under app/sections/
    title: str  # label in the bar
    icon: str  # Material icon, ":material/name:"
    url_path: str  # URL pathname, unique across the pages
    blurb: str  # one line on the Home page
    default: bool = False  # served at the app's root URL


PAGES: tuple[PageSpec, ...] = (
    PageSpec(
        "home.py",
        "Tomorrow",
        ":material/today:",
        "",  # the default page is served at the root URL
        "What is coming tomorrow, where, and how much work it means",
        default=True,
    ),
    PageSpec(
        "statewide_outlook.py",
        "Storm Outlook",
        ":material/map:",
        "storm",
        "Real county outages and day-ahead forecasts",
    ),
    PageSpec(
        "crew_plan.py",
        "Crew Plan",
        ":material/engineering:",
        "crew",
        "Work areas and ranked sweep lists, with the reason for each circuit",
    ),
    PageSpec(
        "circuit_condition.py",
        "Circuit Condition",
        ":material/forest:",
        "condition",
        "Vegetation and aged-equipment hotspots to act on before the weather",
    ),
    PageSpec(
        "ami_alerts.py",
        "AMI Alerts",
        ":material/sensors:",
        "ami",
        "Meter precursor alerts, circuit timelines and waveforms",
    ),
    PageSpec(
        "about_the_data.py",
        "About the Data",
        ":material/info:",
        "about",
        "Sources, and what is real or synthetic, field by field",
    ),
)

ISSUE_DAY_KEY = "issue_day"  # shared across pages; each page's widget has its own key
ISSUE_LABEL = "Forecast day"


@st.cache_resource(show_spinner=False)
def app_config() -> Config:
    """Settings loaded once per process (``config/settings.yaml`` and ``synthetic.yaml``)."""
    return load_config()


def page_objects(folder: Path = SECTIONS_DIR) -> list[st.Page]:
    """``st.Page`` for every entry of :data:`PAGES`, in bar order, scripts read from ``folder``."""
    return [
        st.Page(
            folder / spec.script,
            title=spec.title,
            icon=spec.icon,
            url_path=spec.url_path,
            default=spec.default,
        )
        for spec in PAGES
    ]


def setup_page() -> None:
    """Page config (wide layout, app name in the browser tab) and the shared CSS.

    Called once per run, by the entry script, before :func:`top_navigation`.
    """
    st.set_page_config(page_title=APP_NAME, layout="wide", page_icon="⚡")
    st.markdown(CSS, unsafe_allow_html=True)


def top_navigation() -> None:
    """Show the top navigation bar and run the page the visitor picked (Home by default)."""
    st.navigation(page_objects(), position=NAV_POSITION).run()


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
    """The configured basemap, or the plain fallback when the Display popover's checkbox is ticked.

    Call it once per page run, near the top of the page: it adds one "Display" popover there.
    """
    cfg = app_config()
    with st.popover(DISPLAY_LABEL):
        plain = st.checkbox(PLAIN_MAP_LABEL, key=PLAIN_MAP_KEY)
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


def shared_day(days: Sequence[dt.date]) -> dt.date:
    """The issue day every page shares: the last one picked, clamped to ``days``, else the last."""
    first, last = min(days), max(days)
    picked = st.session_state.get(ISSUE_DAY_KEY, last)
    return min(max(picked, first), last)


def issue_date(days: Sequence[dt.date], page_key: str) -> dt.date:
    """Forecast-day picker shared by every page (changing it on one page changes it on all).

    Each page draws its own widget (key ``issue_<page_key>``) seeded from the shared day, and
    writes the pick back to ``st.session_state[ISSUE_DAY_KEY]``. Returns the forecast day D; the
    forecast for D is issued on D-1.
    """
    picked = st.date_input(
        ISSUE_LABEL,
        value=shared_day(days),
        min_value=min(days),
        max_value=max(days),
        key=f"issue_{page_key}",
        help="The day the outages would happen. The forecast is issued the morning before.",
    )
    st.session_state[ISSUE_DAY_KEY] = picked
    st.caption(issue_caption(picked))
    return picked


def issue_caption(day: dt.date) -> str:
    """One line: the forecast day and when its forecast was issued."""
    issued = day - dt.timedelta(days=1)
    return f"Outlook for {day:%a %b %d, %Y}, issued {issued:%a %b %d} about 10:00 ET"


def driver_text(values: Iterable[Any]) -> str:
    """Driver names as plain words, joined with ", ". Blank and missing entries are skipped."""
    return ", ".join(pretty_feature(str(v)) for v in values if isinstance(v, str) and v)
