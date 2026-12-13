"""The whole Streamlit app runs end to end with AppTest, on the fixture world and on broken copies.

``app/Home.py`` is the entry script: it sets the page up and shows the top navigation bar, which
runs the page the visitor picks from ``app/sections/``. The Tomorrow page is the default. Every
section is also run on its own. The checks cover the navigation, the synthetic and real-data
notes, the forecast-day picker shared by the pages, the CSV downloads, the Crew Plan controls,
and what each page shows when a table or the whole data folder is missing.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from outage.config import REPO_ROOT
from outage.contracts import APP_FILES, APP_METRICS
from outage.ui import data as ui
from outage.ui import format as fmt
from outage.ui.views import ami as ami_view
from outage.ui.views import common, planner, statewide

pytestmark = pytest.mark.integration

APP_ROOT = REPO_ROOT / "app"
ENTRY = APP_ROOT / "Home.py"
RUN_TIMEOUT = 60  # seconds per page run

# Title, script under app/sections/, URL path, default page. Same order as the navigation bar.
PAGE_TABLE: tuple[tuple[str, str, str, bool], ...] = (
    ("Tomorrow", "home.py", "", True),
    ("Storm Outlook", "statewide_outlook.py", "storm", False),
    ("Crew Plan", "crew_plan.py", "crew", False),
    ("Circuit Condition", "circuit_condition.py", "condition", False),
    ("AMI Alerts", "ami_alerts.py", "ami", False),
    ("About the Data", "about_the_data.py", "about", False),
)
ALL_TITLES = [row[0] for row in PAGE_TABLE]
SCRIPT_BY_TITLE = {title: script for title, script, _, _ in PAGE_TABLE}
DEFAULT_TITLE = "Tomorrow"
# Nav label to page heading, where the two differ.
HEADINGS: dict[str, str] = {}  # nav label -> page title, where they differ (none today)
OTHER_TITLES = [title for title in ALL_TITLES if title != DEFAULT_TITLE]
SYNTHETIC_TITLES = ["Tomorrow", "Crew Plan", "Circuit Condition", "AMI Alerts"]
PICKER_TITLES = [
    ("Crew Plan", "issue_crew"),
    ("Circuit Condition", "issue_condition"),
    ("AMI Alerts", "issue_ami"),
]
DOWNLOADS = {
    "Crew Plan": ["Download all work areas (CSV)"],
    "Circuit Condition": [
        "Download vegetation list (CSV)",
        "Download equipment list (CSV)",
        "Download trim backlog (CSV)",
    ],
    "AMI Alerts": ["Download alerts (CSV)"],
}
# A forecast day that is inside the fixture window of every page (June 1 to September 30, 2024).
SHARED_DAY = dt.date(2024, 9, 15)
SHARED_DAY_2 = dt.date(2024, 9, 20)
FOOTER_TEXT = fmt.FOOTER
KPI_CARD_RE = re.compile(
    r'<div class="kpi-card"><div class="kpi-label">(?P<label>.*?)</div>'
    r'<div class="kpi-value">(?P<value>.*?)</div>'
)


@pytest.fixture(autouse=True)
def _fresh_cache():
    """Streamlit caches are process-wide; clear them around every test."""
    # Arrange
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, fixtures_dir: Path) -> Path:
    """Point the app at the committed fixture world."""
    # Arrange
    folder = fixtures_dir / "app"
    monkeypatch.setenv(ui.APP_DIR_ENV, str(folder))
    return folder


@pytest.fixture
def empty_world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the app at an empty data folder: no tables, no metrics."""
    # Arrange
    folder = tmp_path / "empty_app"
    folder.mkdir()
    monkeypatch.setenv(ui.APP_DIR_ENV, str(folder))
    return folder


@pytest.fixture
def broken_world(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fixtures_dir: Path
) -> Callable[..., Path]:
    """Build a copy of the fixture world with tables dropped or rewritten.

    ``drop`` names tables (or ``metrics.json``); ``transform`` maps a table name to a function
    that takes the fixture frame and returns the frame to write.
    """

    def build(
        drop: tuple[str, ...] = (),
        transform: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] | None = None,
        metrics: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> Path:
        folder = tmp_path / "app"
        shutil.copytree(fixtures_dir / "app", folder)
        for name in drop:
            (folder / APP_FILES.get(name, name)).unlink()
        for name, change in (transform or {}).items():
            path = folder / APP_FILES[name]
            change(pd.read_parquet(path)).to_parquet(path, index=False)
        if metrics is not None:
            path = folder / APP_METRICS
            edited = metrics(json.loads(path.read_text(encoding="utf-8")))
            path.write_text(json.dumps(edited), encoding="utf-8")
        monkeypatch.setenv(ui.APP_DIR_ENV, str(folder))
        return folder

    return build


def heading_for(title: str) -> str:
    """The page's own heading (``st.title``), which can differ from its navigation label."""
    return HEADINGS.get(title, title)


def section_path(title: str) -> str:
    """A section's path relative to the entry script, as ``AppTest.switch_page`` wants it."""
    return f"sections/{SCRIPT_BY_TITLE[title]}"


PICKER_KEY = dict(PICKER_TITLES)


def run_entry() -> AppTest:
    """Run the entry script (the Tomorrow page under the top navigation bar)."""
    return AppTest.from_file(str(ENTRY), default_timeout=RUN_TIMEOUT).run()


def open_page(title: str) -> AppTest:
    """Open the app, then pick the page from the navigation bar (Tomorrow needs no pick)."""
    at = run_entry()
    if title != DEFAULT_TITLE:
        at.switch_page(section_path(title)).run()
    return at


def open_on_shared_day(title: str) -> AppTest:
    """Open a page; on the pages with a forecast-day picker, pick the shared test day."""
    at = open_page(title)
    if title in PICKER_KEY:
        at.date_input(key=PICKER_KEY[title]).set_value(SHARED_DAY).run()
    return at


def run_section(title: str) -> AppTest:
    """Run one section script on its own, without the entry script."""
    script = APP_ROOT / "sections" / SCRIPT_BY_TITLE[title]
    return AppTest.from_file(str(script), default_timeout=RUN_TIMEOUT).run()


def markdown_text(at: AppTest) -> str:
    """Every markdown element's text, joined."""
    return "\n".join(element.value for element in at.markdown)


def caption_texts(at: AppTest) -> list[str]:
    return [element.value for element in at.caption]


def info_texts(at: AppTest) -> list[str]:
    return [element.value for element in at.info]


def download_labels(at: AppTest) -> list[str]:
    return [button.label for button in at.get("download_button")]


def kpi_values(at: AppTest) -> dict[str, str]:
    """Label to value for every KPI card on the page."""
    found: dict[str, str] = {}
    for element in at.markdown:
        match = KPI_CARD_RE.search(element.value)
        if match:
            found[match.group("label")] = match.group("value")
    return found


# ---------------------------------------------------------------------------
# navigation and the page configuration
# ---------------------------------------------------------------------------


def test_the_page_table_matches_the_navigation_config() -> None:
    # Arrange
    expected = list(PAGE_TABLE)

    # Act
    actual = [(spec.title, spec.script, spec.url_path, spec.default) for spec in common.PAGES]

    # Assert
    assert actual == expected
    assert all((APP_ROOT / "sections" / script).is_file() for _, script, _, _ in PAGE_TABLE)
    assert not (APP_ROOT / "pages").exists()


def test_the_navigation_bar_sits_at_the_top(world: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    calls: list[dict[str, Any]] = []
    real_navigation = st.navigation

    def spy(pages: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return real_navigation(pages, *args, **kwargs)

    monkeypatch.setattr(st, "navigation", spy)

    # Act
    at = run_entry()

    # Assert
    assert not at.exception
    assert len(calls) == 1
    assert calls[0]["position"] == "top"
    assert common.NAV_POSITION == "top"


def test_the_entry_script_opens_on_tomorrow(world: Path) -> None:
    # Arrange
    expected_banner = fmt.BANNER_SYNTHETIC

    # Act
    at = run_entry()

    # Assert
    assert not at.exception
    assert at.title[0].value == DEFAULT_TITLE
    assert expected_banner in markdown_text(at)


def test_tomorrow_links_to_the_other_five_pages_in_bar_order(world: Path) -> None:
    # Arrange
    at = run_entry()

    # Act
    labels = [link.label for link in at.page_link]

    # Assert
    assert not at.exception
    assert labels == OTHER_TITLES


@pytest.mark.parametrize("title", ALL_TITLES)
def test_each_page_opens_from_the_navigation_bar(world: Path, title: str) -> None:
    # Arrange
    expected_title = heading_for(title)

    # Act
    at = open_page(title)

    # Assert
    assert not at.exception
    assert at.title[0].value == expected_title
    assert FOOTER_TEXT in markdown_text(at)


@pytest.mark.parametrize("title", ALL_TITLES)
def test_each_section_runs_on_its_own(world: Path, title: str) -> None:
    # Arrange
    expected_title = heading_for(title)

    # Act
    at = run_section(title)

    # Assert
    assert not at.exception
    assert at.title[0].value == expected_title


# ---------------------------------------------------------------------------
# banners, real-data notes and the forecast-day picker
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("title", SYNTHETIC_TITLES)
def test_synthetic_banner_on_the_pages_with_synthetic_data(world: Path, title: str) -> None:
    # Arrange
    banner = fmt.BANNER_SYNTHETIC

    # Act
    at = open_page(title)

    # Assert
    assert not at.exception
    assert banner in markdown_text(at)


def test_storm_outlook_shows_the_real_data_note_and_no_synthetic_banner(world: Path) -> None:
    # Arrange
    banner = fmt.BANNER_SYNTHETIC

    # Act
    at = open_page("Storm Outlook")

    # Assert
    assert not at.exception
    assert fmt.REAL_DATA_NOTE in caption_texts(at)
    assert banner not in markdown_text(at)


@pytest.mark.parametrize(("title", "picker_key"), PICKER_TITLES)
def test_the_day_picked_on_tomorrow_carries_to_each_picker_page(
    world: Path, title: str, picker_key: str
) -> None:
    # Arrange
    at = run_entry()
    at.date_input(key="issue_home").set_value(SHARED_DAY).run()

    # Act
    at.switch_page(section_path(title)).run()

    # Assert
    assert not at.exception
    assert at.date_input(key=picker_key).value == SHARED_DAY
    assert at.session_state["issue_day"] == SHARED_DAY


def test_a_day_picked_on_crew_plan_carries_back_to_tomorrow(world: Path) -> None:
    # Arrange
    at = open_page("Crew Plan")
    at.date_input(key="issue_crew").set_value(SHARED_DAY_2).run()

    # Act
    at.switch_page(section_path(DEFAULT_TITLE)).run()

    # Assert
    assert not at.exception
    assert at.date_input(key="issue_home").value == SHARED_DAY_2


# ---------------------------------------------------------------------------
# CSV downloads
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("title", list(DOWNLOADS))
def test_each_csv_download_button_is_on_the_page(world: Path, title: str) -> None:
    # Arrange
    expected = DOWNLOADS[title]

    # Act
    at = open_on_shared_day(title)

    # Assert
    assert not at.exception
    labels = download_labels(at)
    assert all(label in labels for label in expected)


def test_crew_plan_has_a_sweep_list_download_for_each_work_area(world: Path) -> None:
    # Arrange
    at = open_on_shared_day("Crew Plan")

    # Act
    labels = download_labels(at)

    # Assert
    assert not at.exception
    assert any(label.endswith("sweep list (CSV)") for label in labels)


# ---------------------------------------------------------------------------
# Tomorrow
# ---------------------------------------------------------------------------


def test_tomorrow_shows_the_kpi_cards_and_the_top_circuits(world: Path) -> None:
    # Arrange
    expected_labels = {
        "Counties at elevated risk",
        "Expected singles",
        "Circuits to sweep",
        "AMI alerts",
    }

    # Act
    at = open_page(DEFAULT_TITLE)

    # Assert
    assert not at.exception
    assert expected_labels <= set(kpi_values(at))
    assert any("Circuit" in d.value.columns for d in at.dataframe)


# ---------------------------------------------------------------------------
# Storm Outlook
# ---------------------------------------------------------------------------


def test_storm_picker_moves_the_forecast_window(world: Path) -> None:
    # Arrange
    at = open_page("Storm Outlook")
    ordered = statewide.storm_order(ui.load_table("app_storms"))
    window = statewide.storm_window(ordered.iloc[1])

    # Act
    at.selectbox(key="storm").set_value(1).run()

    # Assert
    assert not at.exception
    picked = at.selectbox(key=f"pred_day_{window.start_day}_{window.end_day}")
    assert len(picked.options) == (window.end_day - window.start_day).days + 1


def test_statewide_date_range_is_clamped_to_seven_days(world: Path) -> None:
    # Arrange
    at = open_page("Storm Outlook")
    at.radio(key="statewide_mode").set_value("Date range").run()

    # Act
    at.date_input(key="date_range").set_value(
        (pd.Timestamp("2024-06-01").date(), pd.Timestamp("2024-06-20").date())
    ).run()

    # Assert
    assert not at.exception
    assert any("limited to 7 days" in w.value for w in at.warning)


def test_statewide_date_range_switches_forecast_days(world: Path) -> None:
    # Arrange
    at = open_page("Storm Outlook")
    at.radio(key="statewide_mode").set_value("Date range").run()
    start, end = statewide.default_window(
        ui.load_table("app_storms"), statewide.daily_dates(ui.load_table("app_county_daily"))
    )

    # Act
    at.date_input(key="date_range").set_value((start, end)).run()

    # Assert
    assert not at.exception
    assert len(at.selectbox(key=f"pred_day_{start}_{end}").options) == 3


def test_statewide_options_run_without_error(world: Path) -> None:
    # Arrange
    at = open_page("Storm Outlook")

    # Act
    at.checkbox(key="show_reports").check().run()
    at.radio(key="pred_input").set_value(statewide.PERFECT).run()
    at.checkbox(key="plain_map").check().run()

    # Assert
    assert not at.exception
    assert len(at.dataframe) == 1


# ---------------------------------------------------------------------------
# Crew Plan
# ---------------------------------------------------------------------------


def test_crew_plan_m5_at_50_percent_then_m4_reruns_cleanly(world: Path) -> None:
    # Arrange
    at = open_page("Crew Plan")

    # Act
    at.radio(key="crew_model").set_value(planner.MODEL_M5).run()
    at.radio(key="crew_coverage").set_value("50%").run()
    at.radio(key="crew_model").set_value(planner.MODEL_M4).run()

    # Assert
    # AMI coverage is disabled on M4, so the 50% pick is kept but has no effect.
    assert not at.exception
    assert at.radio(key="crew_coverage").value == "50%"
    assert at.radio(key="crew_coverage").disabled
    assert any("does not apply" in text for text in caption_texts(at))


def test_zero_percent_ami_coverage_on_m5_gives_the_m4_numbers(world: Path) -> None:
    # Arrange
    at = open_page("Crew Plan")
    m4_kpis = kpi_values(at)

    # Act
    at.radio(key="crew_model").set_value(planner.MODEL_M5).run()
    at.radio(key="crew_coverage").set_value("0%").run()

    # Assert
    assert not at.exception
    assert kpi_values(at) == m4_kpis
    assert any("same model as M4" in text for text in caption_texts(at))


def test_sweep_risk_at_the_top_leaves_no_circuits_to_sweep(world: Path) -> None:
    # Arrange
    at = open_page("Crew Plan")

    # Act
    at.slider(key="crew_risk").set_value(1.0).run()

    # Assert
    assert not at.exception
    assert kpi_values(at)["Circuits in the sweep"] == fmt.fmt_int(0)


def test_a_truck_roll_cost_entered_replaces_the_placeholder(world: Path) -> None:
    # Arrange
    at = open_page("Crew Plan")
    assert "placeholder cost" in markdown_text(at)

    # Act
    at.number_input(key="crew_cost").set_value(750.0).run()

    # Assert
    assert not at.exception
    assert "your cost per truck roll" in markdown_text(at)


def test_crew_plan_backtest_table_lists_m4_and_m5(world: Path) -> None:
    # Arrange
    at = open_page("Crew Plan")

    # Act
    tables = [d.value for d in at.dataframe if "Model" in d.value.columns]

    # Assert
    assert not at.exception
    assert any(list(t["Model"]) == [planner.MODEL_M4, planner.MODEL_M5] for t in tables)


def test_crew_plan_plain_basemap_checkbox_switches_the_style(world: Path) -> None:
    # Arrange
    at = open_page("Crew Plan")

    # Act
    at.checkbox(key="plain_map").check().run()

    # Assert
    assert not at.exception
    assert at.checkbox(key="plain_map").value is True


# ---------------------------------------------------------------------------
# Circuit Condition and AMI Alerts
# ---------------------------------------------------------------------------


def test_ami_circuit_picker_follows_the_shared_day(world: Path) -> None:
    # Arrange
    at = open_page("AMI Alerts")
    ids = ami_view.ami_circuit_ids(ui.load_table("app_circuits"), ui.load_table("app_ami"))

    # Act
    at.date_input(key="issue_ami").set_value(SHARED_DAY).run()

    # Assert
    assert not at.exception
    pickers = [s for s in at.selectbox if s.key and s.key.startswith("ami_circuit_")]
    assert [s.key for s in pickers] == [f"ami_circuit_{SHARED_DAY}"]
    assert pickers[0].value in ids


def test_waveform_picker_lists_the_flagged_events(world: Path) -> None:
    # Arrange
    at = open_page("AMI Alerts")
    kinds = ami_view.waveform_kinds(ui.load_table("app_waveform_metrics"))

    # Act
    at.selectbox(key="wave_kind").set_value(kinds[-1]).run()

    # Assert
    assert not at.exception
    assert at.selectbox(key="wave_kind").options == kinds


# ---------------------------------------------------------------------------
# About the Data
# ---------------------------------------------------------------------------


def test_about_page_shows_references_and_the_model_document(world: Path) -> None:
    # Arrange
    expected_reference = "Brelsford et al. (2024)"

    # Act
    at = open_page("About the Data")

    # Assert
    assert not at.exception
    text = markdown_text(at)
    assert expected_reference in text
    assert common.MODEL_DOC in text


# ---------------------------------------------------------------------------
# missing data
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("title", ALL_TITLES)
def test_an_empty_data_folder_shows_the_run_notice(empty_world: Path, title: str) -> None:
    # Arrange
    notice = common.NO_DATA_MESSAGE

    # Act
    at = open_page(title)

    # Assert
    assert not at.exception
    assert notice in info_texts(at)
    assert FOOTER_TEXT in markdown_text(at)


@pytest.mark.parametrize(
    ("title", "drop", "expected"),
    [
        ("Tomorrow", ("app_circuit_risk",), "Circuit risk not available yet."),
        ("Crew Plan", ("app_circuit_risk",), "Circuit risk not available yet."),
        ("Crew Plan", ("app_sweep_daily",), "Sweep backtest not available yet."),
        ("Circuit Condition", ("app_condition",), "Circuit condition not available yet."),
        ("AMI Alerts", ("app_ami",), "AMI signals not available yet."),
        ("AMI Alerts", ("app_waveform_metrics",), "Waveform snippets not available yet."),
        ("Storm Outlook", ("app_storms",), "Storm list not available yet."),
    ],
)
def test_a_missing_table_shows_a_note_instead_of_failing(
    broken_world: Callable[..., Path], title: str, drop: tuple[str, ...], expected: str
) -> None:
    # Arrange
    broken_world(drop=drop)

    # Act
    at = open_page(title)

    # Assert
    assert not at.exception
    assert expected in info_texts(at)


def _no_ami_circuits(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["has_ami"] = 0
    return frame


def _empty_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.iloc[0:0]


def _no_daily_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["p_day_ahead"] = float("nan")
    return frame


def _no_condition_snapshot(frame: pd.DataFrame) -> pd.DataFrame:
    # Every snapshot is dated after the forecast day, so no circuit has one by then.
    frame = frame.copy()
    frame["date"] = pd.Timestamp("2100-01-01")
    return frame


@pytest.mark.parametrize(
    ("title", "transform", "expected"),
    [
        ("AMI Alerts", {"app_circuits": _no_ami_circuits}, "AMI circuit list not available yet."),
        ("Crew Plan", {"app_circuit_risk": _empty_frame}, "Circuit risk not available yet."),
        (
            "Storm Outlook",
            {"app_county_daily": _empty_frame},
            "Daily county outlook not available yet.",
        ),
        (
            "Storm Outlook",
            {"app_county_daily": _no_daily_predictions},
            "Predictions for this day not available yet.",
        ),
        (
            "Circuit Condition",
            {"app_condition": _no_condition_snapshot},
            "Circuit condition snapshot for this day not available yet.",
        ),
    ],
)
def test_an_empty_or_unmatched_table_shows_a_note(
    broken_world: Callable[..., Path],
    title: str,
    transform: dict[str, Callable[[pd.DataFrame], pd.DataFrame]],
    expected: str,
) -> None:
    # Arrange
    broken_world(transform=transform)

    # Act
    at = open_page(title)

    # Assert
    assert not at.exception
    assert expected in info_texts(at)


def test_waveform_with_no_normal_snippet_shows_a_note(broken_world: Callable[..., Path]) -> None:
    # Arrange
    def drop_normal(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[frame["kind"] != "normal"]

    broken_world(transform={"app_waveform_metrics": drop_normal})

    # Act
    at = open_page("AMI Alerts")

    # Assert
    assert not at.exception
    assert "Normal waveform snippet not available yet." in info_texts(at)


def test_waveform_with_only_normal_snippets_shows_a_note(broken_world: Callable[..., Path]) -> None:
    # Arrange
    def only_normal(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[frame["kind"] == "normal"]

    broken_world(transform={"app_waveform_metrics": only_normal})

    # Act
    at = open_page("AMI Alerts")

    # Assert
    assert not at.exception
    assert "Waveform snippets not available yet." in info_texts(at)


@pytest.mark.parametrize("title", ALL_TITLES)
def test_a_missing_metrics_file_breaks_no_page(
    broken_world: Callable[..., Path], title: str
) -> None:
    # Arrange
    broken_world(drop=("metrics.json",))

    # Act
    at = open_page(title)

    # Assert
    assert not at.exception
    assert FOOTER_TEXT in markdown_text(at)
