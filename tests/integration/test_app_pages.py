"""Streamlit pages run end to end with AppTest on the fixture world (and on broken copies).

``app/Home.py`` is the entry script: it shows the top navigation bar and runs the page picked
from ``app/sections/``. Every section is also run on its own. The checks cover the navigation,
banners, the footer, the model and AMI coverage controls, the date-range limit and what each page
shows when a table or the whole data folder is missing.
"""

from __future__ import annotations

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
PAGE_FILES = {
    "home": "sections/home.py",
    "statewide": "sections/statewide_outlook.py",
    "planner": "sections/singles_planner.py",
    "ami": "sections/ami_signals.py",
    "about": "sections/about_the_data.py",
}
PAGE_TITLES = {
    "home": "Michigan Outage Outlook",
    "statewide": "Statewide Outlook",
    "planner": "Singles Planner",
    "ami": "AMI Signals",
    "about": "About the Data",
}
FOOTER_TEXT = fmt.FOOTER
KPI_CARD = re.compile(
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
    """Point the pages at the committed fixture world."""
    # Arrange
    folder = fixtures_dir / "app"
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


def run_page(key: str) -> AppTest:
    """Run one section script on its own, on the current app folder."""
    return AppTest.from_file(str(APP_ROOT / PAGE_FILES[key]), default_timeout=60).run()


def run_entry() -> AppTest:
    """Run the entry script (Home with the top navigation bar) on the current app folder."""
    return AppTest.from_file(str(ENTRY), default_timeout=60).run()


def switch_to(key: str) -> AppTest:
    """Open the entry script, then pick the section from the navigation bar."""
    at = run_entry()
    if key != "home":
        at.switch_page(PAGE_FILES[key]).run()
    return at


def markdown_text(at: AppTest) -> str:
    """Every markdown element's text, joined."""
    return "\n".join(element.value for element in at.markdown)


def kpi_values(at: AppTest) -> dict[str, str]:
    """Label to value for every KPI card on the page."""
    found: dict[str, str] = {}
    for element in at.markdown:
        match = KPI_CARD.search(element.value)
        if match:
            found[match.group("label")] = match.group("value")
    return found


def _info_texts(at: AppTest) -> list[str]:
    return [element.value for element in at.info]


def test_entry_opens_on_home_with_the_top_navigation(world: Path) -> None:
    # Arrange
    default = next(spec for spec in common.PAGES if spec.default)

    # Act
    at = run_entry()

    # Assert
    assert not at.exception
    assert default.title == "Home"
    assert at.title[0].value == PAGE_TITLES["home"]
    assert FOOTER_TEXT in markdown_text(at)


@pytest.mark.parametrize("key", list(PAGE_FILES))
def test_every_page_renders_with_footer(world: Path, key: str) -> None:
    # Arrange
    expected_title = PAGE_TITLES[key]

    # Act
    at = run_page(key)

    # Assert
    assert not at.exception
    assert at.title[0].value == expected_title
    assert FOOTER_TEXT in markdown_text(at)


@pytest.mark.parametrize("key", [key for key in PAGE_FILES if key != "home"])
def test_switching_from_home_to_each_section_works(world: Path, key: str) -> None:
    # Arrange
    at = run_entry()

    # Act
    at.switch_page(PAGE_FILES[key]).run()

    # Assert
    assert not at.exception
    assert at.title[0].value == PAGE_TITLES[key]
    assert FOOTER_TEXT in markdown_text(at)


@pytest.mark.parametrize("key", list(PAGE_FILES))
def test_every_section_is_reached_from_the_navigation_bar(world: Path, key: str) -> None:
    # Arrange / Act
    at = switch_to(key)

    # Assert
    assert not at.exception
    assert at.title[0].value == PAGE_TITLES[key]


def test_home_lists_the_other_pages_and_the_model_document(world: Path) -> None:
    # Arrange
    expected_titles = [spec.title for spec in common.PAGES if not spec.default]

    # Act
    at = run_page("home")

    # Assert
    text = markdown_text(at)
    assert all(f"**{title}**" in text for title in expected_titles)
    assert "Model Performance" not in text
    assert any(common.MODEL_DOC in caption.value for caption in at.caption)


def test_synthetic_banner_on_planner_and_ami_but_not_statewide(world: Path) -> None:
    # Arrange
    banner = fmt.BANNER_SYNTHETIC

    # Act
    planner_text = markdown_text(run_page("planner"))
    ami_text = markdown_text(run_page("ami"))
    statewide_text = markdown_text(run_page("statewide"))

    # Assert
    assert banner in planner_text
    assert banner in ami_text
    assert banner not in statewide_text


def test_planner_mean_risk_follows_the_model_toggle(world: Path) -> None:
    # Arrange
    at = run_page("planner")
    day = planner.page_default_date()
    m4_mean = fmt.fmt_pct(float(ui.circuit_day(day, "M4")["risk"].dropna().mean()), 1)
    m5_mean = fmt.fmt_pct(float(ui.circuit_day(day, "M5")["risk"].dropna().mean()), 1)

    # Act
    m4_kpis = kpi_values(at)
    at.radio(key="model").set_value(planner.MODEL_M5).run()
    m5_kpis = kpi_values(at)

    # Assert
    assert not at.exception
    assert m4_kpis["Mean circuit risk"] == m4_mean
    assert m5_kpis["Mean circuit risk"] == m5_mean
    assert m4_mean != m5_mean


def test_ami_coverage_50_percent_selects_the_cov50_model(world: Path) -> None:
    # Arrange
    at = run_page("planner")
    day = planner.page_default_date()
    cov50 = ui.circuit_day(day, "M5_cov50")["risk"].dropna()
    expected = fmt.fmt_pct(float(cov50.mean()), 1)

    # Act
    at.radio(key="model").set_value(planner.MODEL_M5).run()
    at.radio(key="coverage").set_value("50%").run()

    # Assert
    assert not at.exception
    assert kpi_values(at)["Mean circuit risk"] == expected


def test_zero_percent_coverage_on_m5_matches_m4(world: Path) -> None:
    # Arrange
    at = run_page("planner")
    m4_value = kpi_values(at)["Mean circuit risk"]

    # Act
    at.radio(key="model").set_value(planner.MODEL_M5).run()
    at.radio(key="coverage").set_value("0%").run()

    # Assert
    assert kpi_values(at)["Mean circuit risk"] == m4_value
    assert any("same model as M4" in c.value for c in at.caption)


def test_m4_ignores_coverage_and_says_so(world: Path) -> None:
    # Arrange
    at = run_page("planner")

    # Act
    at.radio(key="model").set_value(planner.MODEL_M4).run()

    # Assert
    assert not at.exception
    assert any("does not apply" in c.value for c in at.caption)


def test_planner_sweep_slider_to_the_top_leaves_no_circuits(world: Path) -> None:
    # Arrange
    at = run_page("planner")

    # Act
    at.slider(key="sweep_risk").set_value(1.0).run()

    # Assert
    assert not at.exception
    assert "No circuits meet the risk and distance rules on this day." in _info_texts(at)


def test_entered_truck_roll_cost_replaces_the_placeholder(world: Path) -> None:
    # Arrange
    at = run_page("planner")

    # Act
    at.number_input(key="sweep_cost").set_value(750.0).run()

    # Assert
    assert not at.exception
    assert any(c.value.startswith("Cost supplied by the user") for c in at.caption)


def test_planner_backtest_table_lists_m4_and_m5(world: Path) -> None:
    # Arrange
    at = run_page("planner")

    # Act
    tables = [d.value for d in at.dataframe if "Model" in d.value.columns]

    # Assert
    assert any(list(t["Model"]) == [planner.MODEL_M4, planner.MODEL_M5] for t in tables)


def test_statewide_date_range_is_clamped_to_seven_days(world: Path) -> None:
    # Arrange
    at = run_page("statewide")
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
    at = run_page("statewide")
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
    at = run_page("statewide")

    # Act
    at.checkbox(key="show_reports").check().run()
    at.radio(key="pred_input").set_value(statewide.PERFECT).run()
    at.checkbox(key="plain_map").check().run()

    # Assert
    assert not at.exception
    assert len(at.dataframe) == 1


def test_ami_opens_on_the_showcase_single_or_the_busiest_day(world: Path) -> None:
    # Arrange
    at = run_page("ami")
    ami = ui.load_table("app_ami")
    dates = ami_view.ami_dates(ami, ui.load_table("app_circuit_risk"))
    shown = ami_view.showcase(ami, dates)
    expected_date = shown[0] if shown else ami_view.default_ami_date(ami, dates)

    # Act
    selected_date = at.selectbox(key="ami_date").value
    circuit_keys = [s.key for s in at.selectbox if s.key and s.key.startswith("ami_circuit_")]

    # Assert
    assert not at.exception
    assert selected_date == expected_date
    assert len(circuit_keys) == 1
    circuit = at.selectbox(key=circuit_keys[0]).value
    assert circuit in ami_view.ami_circuit_ids(ui.load_table("app_circuits"), ami)
    if shown:
        assert circuit == shown[1]


def test_ami_on_another_day_defaults_to_the_highest_m5_risk_circuit(world: Path) -> None:
    # Arrange
    at = run_page("ami")
    ami = ui.load_table("app_ami")
    dates = ami_view.ami_dates(ami, ui.load_table("app_circuit_risk"))
    other = next(d for d in dates if d != at.selectbox(key="ami_date").value)
    ids = ami_view.ami_circuit_ids(ui.load_table("app_circuits"), ami)
    expected = ami_view.default_ami_circuit(ui.circuit_day(other, "M5"), ids)

    # Act
    at.selectbox(key="ami_date").set_value(other).run()

    # Assert
    assert not at.exception
    assert at.selectbox(key=f"ami_circuit_{other}").value == expected


def test_about_page_shows_coverage_and_references(world: Path) -> None:
    # Arrange
    expected = "Brelsford et al. (2024)"

    # Act
    at = run_page("about")

    # Assert
    assert not at.exception
    assert expected in markdown_text(at)


@pytest.mark.parametrize("key", list(PAGE_FILES))
def test_missing_app_folder_shows_the_run_notice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, key: str
) -> None:
    # Arrange
    monkeypatch.setenv(ui.APP_DIR_ENV, str(tmp_path))

    # Act
    at = run_page(key)

    # Assert
    assert not at.exception
    assert any("python -m outage app-data" in text for text in _info_texts(at))
    assert FOOTER_TEXT in markdown_text(at)


def test_entry_without_app_folder_shows_the_run_notice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Arrange
    monkeypatch.setenv(ui.APP_DIR_ENV, str(tmp_path))

    # Act
    at = run_entry()

    # Assert
    assert not at.exception
    assert any("python -m outage app-data" in text for text in _info_texts(at))
    assert FOOTER_TEXT in markdown_text(at)


@pytest.mark.parametrize(
    ("key", "drop", "expected"),
    [
        ("planner", ("app_circuit_risk",), "Circuit risk not available yet."),
        ("planner", ("app_sweep_daily",), "Sweep backtest not available yet."),
        ("ami", ("app_ami",), "AMI signals not available yet."),
        ("ami", ("app_waveform_metrics",), "Waveform snippets not available yet."),
        ("statewide", ("app_storms",), "Storm list not available yet."),
    ],
)
def test_a_missing_table_shows_a_note_instead_of_failing(
    broken_world: Callable[..., Path], key: str, drop: tuple[str, ...], expected: str
) -> None:
    # Arrange
    broken_world(drop=drop)

    # Act
    at = run_page(key)

    # Assert
    assert not at.exception
    assert expected in _info_texts(at)


def _no_ami_circuits(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["has_ami"] = 0
    return frame


def _ami_dates_outside_risk(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["date"] = frame["date"] + pd.DateOffset(years=5)
    return frame


def _empty_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.iloc[0:0]


def _no_daily_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["p_day_ahead"] = float("nan")
    return frame


@pytest.mark.parametrize(
    ("key", "transform", "expected"),
    [
        ("ami", {"app_circuits": _no_ami_circuits}, "AMI circuit list not available yet."),
        (
            "ami",
            {"app_ami": _ami_dates_outside_risk},
            "Days with both AMI signals and circuit risk not available yet.",
        ),
        ("planner", {"app_circuit_risk": _empty_frame}, "Circuit risk not available yet."),
        (
            "statewide",
            {"app_county_daily": _empty_frame},
            "Daily county outlook not available yet.",
        ),
        (
            "statewide",
            {"app_county_daily": _no_daily_predictions},
            "Predictions for this day not available yet.",
        ),
    ],
)
def test_an_empty_or_unmatched_table_shows_a_note(
    broken_world: Callable[..., Path],
    key: str,
    transform: dict[str, Callable[[pd.DataFrame], pd.DataFrame]],
    expected: str,
) -> None:
    # Arrange
    broken_world(transform=transform)

    # Act
    at = run_page(key)

    # Assert
    assert not at.exception
    assert expected in _info_texts(at)


def test_waveform_with_no_normal_snippet_shows_a_note(broken_world: Callable[..., Path]) -> None:
    # Arrange
    def drop_normal(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[frame["kind"] != "normal"]

    broken_world(transform={"app_waveform_metrics": drop_normal})

    # Act
    at = run_page("ami")

    # Assert
    assert not at.exception
    assert "Normal waveform snippet not available yet." in _info_texts(at)


def test_waveform_with_only_normal_snippets_shows_a_note(broken_world: Callable[..., Path]) -> None:
    # Arrange
    def only_normal(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[frame["kind"] == "normal"]

    broken_world(transform={"app_waveform_metrics": only_normal})

    # Act
    at = run_page("ami")

    # Assert
    assert not at.exception
    assert "Waveform snippets not available yet." in _info_texts(at)


def test_metrics_missing_still_renders_county_tables_on_home(
    broken_world: Callable[..., Path],
) -> None:
    # Arrange
    broken_world(drop=("metrics.json",))

    # Act
    at = run_page("home")

    # Assert
    assert not at.exception
    assert kpi_values(at)["Counties covered"] == fmt.fmt_int(len(ui.load_table("app_counties")))


def test_plain_basemap_checkbox_switches_the_style(world: Path) -> None:
    # Arrange
    at = run_page("planner")

    # Act
    at.checkbox(key="plain_map").check().run()

    # Assert
    assert not at.exception
    assert at.checkbox(key="plain_map").value is True
