"""Offline unit tests for the pure helpers behind the Streamlit page views (small frames only)."""

from __future__ import annotations

import datetime as dt
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from outage.config import REPO_ROOT
from outage.ui import data as ui_data
from outage.ui.format import CSS
from outage.ui.maps import resolve_map_style
from outage.ui.views import ami, common, home, planner, statewide

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# common
# ---------------------------------------------------------------------------


def test_driver_text_skips_blank_and_missing_entries():
    # Arrange
    values = ["fc1_gust_max_mph", "", float("nan"), "leaf_on"]

    # Act
    text = common.driver_text(values)

    # Assert
    assert text == "gust max mph (day-ahead), leaf on"


def test_driver_text_is_empty_for_no_drivers():
    # Arrange
    values = ["", None]

    # Act
    text = common.driver_text(values)

    # Assert
    assert text == ""


def _page_rows_script() -> None:
    # Run by AppTest: st.Page objects can only be built during a script run.
    import streamlit as st

    from outage.ui.views import common as view_common

    st.session_state["rows"] = [
        (page.title, page.url_path, page.icon) for page in view_common.page_objects()
    ]


def _map_style_script() -> None:
    # Run by AppTest: map_style() draws the Display popover, so it needs a script run.
    import streamlit as st

    from outage.ui.views import common as view_common

    st.session_state["style"] = view_common.map_style()


def test_page_specs_point_at_existing_sections_with_one_default_page():
    # Arrange
    specs = common.PAGES

    # Act
    scripts_exist = [(common.SECTIONS_DIR / spec.script).is_file() for spec in specs]
    defaults = [spec.title for spec in specs if spec.default]
    urls = [spec.url_path for spec in specs]
    titles = [spec.title for spec in specs]

    # Assert
    assert all(scripts_exist)
    assert defaults == ["Tomorrow"]
    assert specs[0].default
    assert len(set(urls)) == len(urls)
    assert len(set(titles)) == len(titles)


def test_pages_are_the_six_planner_pages_with_their_url_paths():
    # Arrange
    expected = [
        ("Tomorrow", ""),
        ("Storm Outlook", "storm"),
        ("Crew Plan", "crew"),
        ("Circuit Condition", "condition"),
        ("AMI Alerts", "ami"),
        ("About the Data", "about"),
    ]

    # Act
    rows = [(spec.title, spec.url_path) for spec in common.PAGES]

    # Assert
    assert rows == expected


def test_page_objects_follow_the_bar_order_with_titles_icons_and_urls():
    # Arrange
    expected = [(spec.title, spec.url_path, spec.icon) for spec in common.PAGES]

    # Act
    at = AppTest.from_function(_page_rows_script).run()

    # Assert
    assert not at.exception
    assert at.session_state["rows"] == expected


def test_top_navigation_builds_the_bar_on_top_and_runs_the_chosen_page(monkeypatch):
    # Arrange
    calls: dict[str, object] = {}

    class FakeNavigation:
        def run(self) -> None:
            calls["ran"] = True

    def fake_navigation(pages, *, position):
        calls["position"] = position
        calls["count"] = len(pages)
        return FakeNavigation()

    monkeypatch.setattr(common.st, "navigation", fake_navigation)

    # Act
    common.top_navigation()

    # Assert
    assert calls == {"position": "top", "count": len(common.PAGES), "ran": True}


def test_setup_page_sets_the_app_name_wide_layout_and_the_css(monkeypatch):
    # Arrange
    calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        common.st, "set_page_config", lambda **kwargs: calls.append(("config", kwargs))
    )
    monkeypatch.setattr(
        common.st, "markdown", lambda body, **kwargs: calls.append(("markdown", {"body": body}))
    )

    # Act
    common.setup_page()

    # Assert
    assert calls[0] == (
        "config",
        {"page_title": common.APP_NAME, "layout": "wide", "page_icon": "⚡"},
    )
    assert calls[1] == ("markdown", {"body": CSS})


def test_map_style_is_the_configured_basemap_until_the_popover_box_is_ticked():
    # Arrange
    cfg = common.app_config()
    configured = resolve_map_style(
        str(cfg.get("app.map_style", common.DEFAULT_MAP_STYLE)),
        str(cfg.get("app.fallback_map_style", common.DEFAULT_FALLBACK_STYLE)),
        tiles_ok=True,
    )
    plain = resolve_map_style(
        str(cfg.get("app.map_style", common.DEFAULT_MAP_STYLE)),
        str(cfg.get("app.fallback_map_style", common.DEFAULT_FALLBACK_STYLE)),
        tiles_ok=False,
    )
    at = AppTest.from_function(_map_style_script).run()

    # Act
    before = at.session_state["style"]
    at.checkbox(key=common.PLAIN_MAP_KEY).check().run()
    after = at.session_state["style"]

    # Assert
    assert before == configured
    assert after == plain
    assert before != after
    popover = at.get("popover")[0]
    assert popover.proto.popover.label == common.DISPLAY_LABEL
    assert popover.checkbox(key=common.PLAIN_MAP_KEY).label == common.PLAIN_MAP_LABEL


# ---------------------------------------------------------------------------
# statewide
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (
            dt.date(2024, 7, 1),
            dt.date(2024, 7, 3),
            (dt.date(2024, 7, 1), dt.date(2024, 7, 3), False),
        ),
        (
            dt.date(2024, 7, 3),
            dt.date(2024, 7, 1),
            (dt.date(2024, 7, 1), dt.date(2024, 7, 3), False),
        ),
        (
            dt.date(2024, 7, 1),
            dt.date(2024, 7, 20),
            (dt.date(2024, 7, 1), dt.date(2024, 7, 7), True),
        ),
    ],
)
def test_clamp_window_orders_and_caps_the_span(start, end, expected):
    # Arrange
    limit = statewide.MAX_WINDOW_DAYS

    # Act
    result = statewide.clamp_window(start, end, max_days=limit)

    # Assert
    assert result == expected


def test_as_range_accepts_a_single_day_a_pair_and_nothing():
    # Arrange
    fallback = dt.date(2024, 7, 1)
    day = dt.date(2024, 7, 5)

    # Act
    single = statewide.as_range(day, fallback)
    pair = statewide.as_range((day, dt.date(2024, 7, 6)), fallback)
    partial = statewide.as_range((day,), fallback)
    empty = statewide.as_range((), fallback)

    # Assert
    assert single == (day, day)
    assert pair == (day, dt.date(2024, 7, 6))
    assert partial == (day, day)
    assert empty == (fallback, fallback)


def test_window_days_lists_every_day_inclusive():
    # Arrange
    start, end = dt.date(2024, 7, 30), dt.date(2024, 8, 1)

    # Act
    days = statewide.window_days(start, end)

    # Assert
    assert days == [dt.date(2024, 7, 30), dt.date(2024, 7, 31), dt.date(2024, 8, 1)]


def test_day_window_uses_detroit_midnight_in_utc():
    # Arrange
    start, end = dt.date(2024, 7, 15), dt.date(2024, 7, 15)

    # Act
    window = statewide.day_window(start, end)

    # Assert
    assert window.start_ts == pd.Timestamp("2024-07-15 04:00", tz="UTC")
    assert window.end_ts == pd.Timestamp("2024-07-16 04:00", tz="UTC")
    assert window.start_day == start and window.end_day == end


def test_storm_window_includes_the_last_hour_and_keeps_local_days():
    # Arrange
    row = pd.Series(
        {
            "start_ts": pd.Timestamp("2024-07-15 18:00", tz="UTC"),
            "end_ts": pd.Timestamp("2024-07-17 17:00", tz="UTC"),
            "start_date": pd.Timestamp("2024-07-15"),
            "end_date": pd.Timestamp("2024-07-17"),
        }
    )

    # Act
    window = statewide.storm_window(row)

    # Assert
    assert window.start_ts == pd.Timestamp("2024-07-15 18:00", tz="UTC")
    assert window.end_ts == pd.Timestamp("2024-07-17 18:00", tz="UTC")
    assert (window.start_day, window.end_day) == (dt.date(2024, 7, 15), dt.date(2024, 7, 17))


def test_storm_order_puts_the_largest_storm_first():
    # Arrange
    storms = pd.DataFrame({"label": ["small", "big"], "customer_hours": [10.0, 99.0]})

    # Act
    ordered = statewide.storm_order(storms)

    # Assert
    assert list(ordered["label"]) == ["big", "small"]


def test_daily_dates_are_sorted_and_distinct():
    # Arrange
    daily = pd.DataFrame({"date": pd.to_datetime(["2024-07-02", "2024-07-01", "2024-07-02"])})

    # Act
    dates = statewide.daily_dates(daily)

    # Assert
    assert dates == [dt.date(2024, 7, 1), dt.date(2024, 7, 2)]


def test_default_window_starts_at_the_largest_storm_and_stays_in_range():
    # Arrange
    dates = [dt.date(2024, 7, d) for d in range(1, 11)]
    storms = pd.DataFrame(
        {"start_date": pd.to_datetime(["2024-07-08", "2024-07-02"]), "customer_hours": [1.0, 5.0]}
    )

    # Act
    start, end = statewide.default_window(storms, dates)

    # Assert
    assert start == dt.date(2024, 7, 2)
    assert end == dt.date(2024, 7, 4)


def test_default_window_without_storms_starts_on_the_first_day():
    # Arrange
    dates = [dt.date(2024, 7, 1), dt.date(2024, 7, 2)]

    # Act
    start, end = statewide.default_window(pd.DataFrame(), dates)

    # Assert
    assert start == dt.date(2024, 7, 1)
    assert end == dt.date(2024, 7, 2)


def test_default_window_clamps_a_storm_start_past_the_data():
    # Arrange
    dates = [dt.date(2024, 7, 1), dt.date(2024, 7, 2)]
    storms = pd.DataFrame({"start_date": pd.to_datetime(["2030-01-01"]), "customer_hours": [1.0]})

    # Act
    start, end = statewide.default_window(storms, dates)

    # Assert
    assert start == dt.date(2024, 7, 2)
    assert end == dt.date(2024, 7, 2)


def test_prediction_column_and_forecast_label():
    # Arrange
    day = dt.date(2024, 7, 15)

    # Act
    column = statewide.prediction_column(statewide.PERFECT)
    label = statewide.forecast_label(day)

    # Assert
    assert column == "p_perfect"
    assert label == "Mon Jul 15 (forecast issued Sun Jul 14)"


def test_reports_in_window_keeps_only_days_inside():
    # Arrange
    reports = pd.DataFrame(
        {"date": pd.to_datetime(["2024-07-14", "2024-07-15", "2024-07-17", "2024-07-18"])}
    )
    window = statewide.day_window(dt.date(2024, 7, 15), dt.date(2024, 7, 17))

    # Act
    kept = statewide.reports_in_window(reports, window)

    # Assert
    assert list(kept["date"].dt.day) == [15, 17]


def test_county_table_sorts_by_probability_and_formats_each_column():
    # Arrange
    day = pd.DataFrame(
        {
            "county": ["Oakland", "Wayne", "Macomb"],
            "county_fips": ["26125", "26163", "26099"],
            "p_day_ahead": [0.2, 0.9, np.nan],
            "customer_hours_pred": [10.0, 1234.5, np.nan],
            "customer_hours": [9.0, 2000.0, 0.0],
            "y_outage_day": np.array([0, 1, 0], dtype=np.int8),
            "driver_1": ["fc1_gust_max_mph", "", ""],
            "driver_2": ["", "fc1_precip_in", None],
            "driver_3": ["", "", None],
        }
    )

    # Act
    table = statewide.county_table(day, "p_day_ahead")

    # Assert
    assert list(table["County"]) == ["Wayne", "Oakland", "Macomb"]
    assert list(table["P(outage day)"]) == ["90%", "20%", "—"]
    assert list(table["Predicted customer-hours"]) == ["1,235", "10", "—"]
    assert list(table["Actual outage day"]) == ["Yes", "No", "No"]
    assert list(table["Top drivers"]) == ["precip in (day-ahead)", "gust max mph (day-ahead)", ""]


def test_county_table_is_empty_with_its_columns_when_no_rows():
    # Arrange
    day = pd.DataFrame(columns=["county"])

    # Act
    table = statewide.county_table(day, "p_day_ahead")

    # Assert
    assert table.empty
    assert list(table.columns) == list(statewide.COUNTY_COLUMNS)


# ---------------------------------------------------------------------------
# planner
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "coverage", "expected"),
    [
        (planner.MODEL_M4, "0%", "M4"),
        (planner.MODEL_M4, "100%", "M4"),
        (planner.MODEL_M5, "0%", "M4"),
        (planner.MODEL_M5, "50%", "M5_cov50"),
        (planner.MODEL_M5, "100%", "M5"),
    ],
)
def test_model_key_maps_the_radio_choices(model, coverage, expected):
    # Arrange
    choices = (model, coverage)

    # Act
    key = planner.model_key(*choices)

    # Assert
    assert key == expected


def test_model_key_rejects_unknown_choices():
    # Arrange
    bad_model = "M9"
    bad_coverage = "75%"

    # Act
    with pytest.raises(ValueError, match="unknown model"):
        planner.model_key(bad_model, "0%")
    with pytest.raises(ValueError, match="unknown AMI coverage"):
        planner.model_key(planner.MODEL_M5, bad_coverage)

    # Assert
    assert planner.model_key(planner.MODEL_M4, "0%") == "M4"


def _risk_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-07-01", "2024-07-01", "2024-07-02", "2024-07-02"]),
            "risk": [0.1, 0.2, 0.9, np.nan],
        }
    )


def test_map_frame_fills_missing_risk_and_drivers_without_touching_the_input():
    # Arrange
    frame = pd.DataFrame(
        {
            "risk": [np.nan, 0.5],
            "driver_1": [None, "x"],
            "driver_2": [np.nan, "y"],
            "driver_3": [None, None],
        }
    )

    # Act
    out = planner.map_frame(frame)

    # Assert
    assert list(out["risk"]) == [0.0, 0.5]
    assert list(out["driver_1"]) == ["", "x"]
    assert np.isnan(frame.loc[0, "risk"])


def test_cost_argument_is_none_only_for_the_unchanged_placeholder():
    # Arrange
    placeholder = 500.0

    # Act
    unchanged = planner.cost_argument(500.0, placeholder)
    changed = planner.cost_argument(750, placeholder)

    # Assert
    assert unchanged is None
    assert changed == 750.0


def test_work_point_frame_renames_the_day_ahead_probability():
    # Arrange
    county_day = pd.DataFrame({"county_fips": ["26163"], "p_day_ahead": [0.4], "other": [1]})

    # Act
    points = planner.work_point_frame(county_day)

    # Assert
    assert list(points.columns) == ["county_fips", "p_outage"]
    assert points["p_outage"].tolist() == [0.4]


def test_backtest_table_skips_models_without_rows_and_guards_zero_singles():
    # Arrange
    sweep_daily = pd.DataFrame(
        {
            "model": ["M5", "M5", "M4"],
            "singles": [0.0, 0.0, 4.0],
            "captured": [0.0, 0.0, 2.0],
            "hidden_singles": [0.0, 0.0, 0.0],
            "hidden_captured": [0.0, 0.0, 0.0],
        }
    )

    # Act
    table = planner.backtest_table(sweep_daily)

    # Assert
    assert list(table["Model"]) == [planner.MODEL_M4, planner.MODEL_M5]
    assert list(table["Singles captured"]) == ["50%", "—"]
    assert list(table["Hidden singles captured"]) == ["—", "—"]


def test_backtest_table_is_empty_without_known_models():
    # Arrange
    sweep_daily = pd.DataFrame({"model": ["M5_cov50"], "singles": [1.0]})

    # Act
    table = planner.backtest_table(sweep_daily)

    # Assert
    assert table.empty
    assert list(table.columns) == list(planner.BACKTEST_COLUMNS)


# ---------------------------------------------------------------------------
# ami
# ---------------------------------------------------------------------------


def test_ami_dates_keep_days_with_both_ami_rows_and_risk():
    # Arrange
    ami_frame = pd.DataFrame({"date": pd.to_datetime(["2024-07-01", "2024-07-02"])})
    risk = pd.DataFrame({"date": pd.to_datetime(["2024-07-02", "2024-07-03"])})

    # Act
    dates = ami.ami_dates(ami_frame, risk)

    # Assert
    assert dates == [dt.date(2024, 7, 2)]


def test_default_ami_date_is_the_busiest_listed_day_or_the_latest():
    # Arrange
    ami_frame = pd.DataFrame(
        {"date": pd.to_datetime(["2024-07-01", "2024-07-02", "2024-07-03"]), "n_singles": [1, 5, 0]}
    )
    listed = [dt.date(2024, 7, 1), dt.date(2024, 7, 2), dt.date(2024, 7, 3)]
    quiet = ami_frame.assign(n_singles=[0, 0, 0])

    # Act
    busiest = ami.default_ami_date(ami_frame, listed)
    no_singles = ami.default_ami_date(quiet, listed)

    # Assert
    assert busiest == dt.date(2024, 7, 2)
    assert no_singles == dt.date(2024, 7, 3)


def test_ami_circuit_ids_need_meters_and_an_ami_row():
    # Arrange
    circuits = pd.DataFrame(
        {"circuit_id": ["C2", "C1", "C3"], "has_ami": np.array([1, 1, 0], dtype=np.int8)}
    )
    ami_frame = pd.DataFrame({"circuit_id": ["C1", "C2", "C3"]})

    # Act
    ids = ami.ami_circuit_ids(circuits, ami_frame)

    # Assert
    assert ids == ["C1", "C2"]


def test_default_ami_circuit_takes_the_highest_risk_or_the_first_id():
    # Arrange
    day_risk = pd.DataFrame({"circuit_id": ["C1", "C2", "C3"], "risk": [0.2, np.nan, 0.7]})
    unscored = pd.DataFrame({"circuit_id": ["C1"], "risk": [np.nan]})

    # Act
    best = ami.default_ami_circuit(day_risk, ["C1", "C2", "C3"])
    fallback = ami.default_ami_circuit(unscored, ["C1"])

    # Assert
    assert best == "C3"
    assert fallback == "C1"


def test_waveform_kinds_snippets_and_choice():
    # Arrange
    metrics = pd.DataFrame(
        {
            "snippet_id": ["normal_00", "sag_01", "sag_00"],
            "kind": ["normal", "sag", "sag"],
        }
    )

    # Act
    kinds = ami.waveform_kinds(metrics)
    first_sag = ami.snippet_for(metrics, "sag")
    missing = ami.snippet_for(metrics, "momentary")
    choice = ami.waveform_choice(metrics, "sag")
    no_choice = ami.waveform_choice(metrics, "momentary")

    # Assert
    assert kinds == ["sag"]
    assert first_sag == "sag_00"
    assert missing is None
    assert choice == ("normal_00", "sag_00")
    assert no_choice is None


def test_waveform_table_formats_each_measure():
    # Arrange
    normal = {"rms_pu": 0.99, "sag_depth_pu": 0.0, "duration_ms": 0.0, "thd_pct": 1.2}
    event = {"rms_pu": 0.82, "sag_depth_pu": 0.3, "duration_ms": 10.0, "thd_pct": np.nan}

    # Act
    table = ami.waveform_table(normal, event, "Flagged: sag")

    # Assert
    assert list(table["Measure"]) == ["RMS (pu)", "Sag depth (pu)", "Duration (ms)", "THD (%)"]
    assert list(table["Flagged: sag"]) == ["0.82", "0.30", "10", "—"]


def test_peak_day_index_picks_the_day_with_most_customer_hours() -> None:
    # Arrange
    days = [dt.date(2023, 2, 20), dt.date(2023, 2, 21), dt.date(2023, 2, 22)]
    daily = pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-02-20", "2023-02-22", "2023-02-22", "2023-03-01"]),
            "customer_hours": [10.0, 300.0, 50.0, 9999.0],  # the last day is outside the window
        }
    )
    # Act
    peak = statewide.peak_day_index(daily, days)
    quiet = statewide.peak_day_index(daily.assign(customer_hours=0.0), days)
    empty = statewide.peak_day_index(daily.iloc[0:0], days)
    # Assert
    assert peak == 2
    assert quiet == 0
    assert empty == 0


def _ami_rows(circuit: str, signatures: list[int], singles: list[int]) -> pd.DataFrame:
    days = pd.date_range("2024-07-01", periods=len(signatures), freq="D")
    return pd.DataFrame(
        {
            "circuit_id": circuit,
            "date": days,
            "incipient_signature_count": signatures,
            "n_singles": singles,
        }
    )


def test_showcase_picks_the_single_with_most_signatures_seen_by_d_minus_2():
    # Arrange: A has 3 signatures up to D-2 before its single on day 6; B has 5 but only on
    # D-1, which a forecast issued that morning cannot see
    a = _ami_rows("A", [1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 1])
    b = _ami_rows("B", [0, 0, 0, 0, 5, 0], [0, 0, 0, 0, 0, 1])
    rows = pd.concat([b, a], ignore_index=True)
    dates = [d.date() for d in pd.date_range("2024-07-01", periods=6, freq="D")]

    # Act
    pick = ami.showcase(rows, dates)

    # Assert
    assert pick == (dt.date(2024, 7, 6), "A")


def test_showcase_is_none_without_an_announced_single():
    # Arrange
    quiet = _ami_rows("A", [0, 0, 0, 0], [0, 0, 1, 0])
    dates = [d.date() for d in pd.date_range("2024-07-01", periods=4, freq="D")]

    # Act
    no_hit = ami.showcase(quiet, dates)
    no_column = ami.showcase(quiet.drop(columns="incipient_signature_count"), dates)
    no_dates = ami.showcase(quiet, [])

    # Assert
    assert no_hit is None
    assert no_column is None
    assert no_dates is None


def test_showcase_ignores_stuck_readings_and_singles_after_a_recent_one():
    # Arrange: A's signatures are a stuck run (identical days) apart from the first;
    # B has more real signatures but already had a single within the quiet window; C is clean
    dates = [d.date() for d in pd.date_range("2024-07-01", periods=8, freq="D")]
    a = _ami_rows("A", [3, 3, 3, 3, 3, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1])
    a = a.assign(momentary_count=0, sag_count=0, voltage_std_pu=0.01)
    b = _ami_rows("B", [1, 2, 1, 2, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 1])
    c = _ami_rows("C", [0, 1, 0, 2, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1])
    for frame in (b, c):
        frame["momentary_count"] = range(len(frame))
        frame["sag_count"] = 0
        frame["voltage_std_pu"] = 0.01
    rows = pd.concat([a, b, c], ignore_index=True)

    # Act
    pick = ami.showcase(rows, dates)

    # Assert: A counts 3 (one real day), B is excluded, C counts 3 on two real days
    assert pick == (dt.date(2024, 7, 8), "A")
    assert ami.showcase(rows[rows["circuit_id"] != "A"], dates) == (dt.date(2024, 7, 8), "C")


# ---------------------------------------------------------------------------
# shared issue date
# ---------------------------------------------------------------------------

DAYS = [dt.date(2024, 7, 1), dt.date(2024, 7, 2), dt.date(2024, 7, 3)]


def _issue_script(page_key: str = "a") -> None:
    # Run by AppTest: issue_date() draws a date picker, so it needs a script run.
    import datetime as dt_

    import streamlit as st

    from outage.ui.views import common as view_common

    days = [dt_.date(2024, 7, 1), dt_.date(2024, 7, 2), dt_.date(2024, 7, 3)]
    st.session_state["picked"] = view_common.issue_date(days, page_key)


def test_shared_day_defaults_to_the_last_day_and_clamps_a_stale_pick():
    # Arrange
    def script() -> None:
        import datetime as dt_

        import streamlit as st

        from outage.ui.views import common as view_common

        days = [dt_.date(2024, 7, 1), dt_.date(2024, 7, 3)]
        st.session_state["fresh"] = view_common.shared_day(days)
        st.session_state[view_common.ISSUE_DAY_KEY] = dt_.date(2024, 6, 1)
        st.session_state["early"] = view_common.shared_day(days)
        st.session_state[view_common.ISSUE_DAY_KEY] = dt_.date(2025, 1, 1)
        st.session_state["late"] = view_common.shared_day(days)
        st.session_state[view_common.ISSUE_DAY_KEY] = dt_.date(2024, 7, 2)
        st.session_state["inside"] = view_common.shared_day(days)

    # Act
    at = AppTest.from_function(script).run()

    # Assert
    assert not at.exception
    assert at.session_state["fresh"] == dt.date(2024, 7, 3)
    assert at.session_state["early"] == dt.date(2024, 7, 1)
    assert at.session_state["late"] == dt.date(2024, 7, 3)
    assert at.session_state["inside"] == dt.date(2024, 7, 2)


def test_issue_date_opens_on_the_last_day_and_writes_the_pick_back():
    # Arrange
    at = AppTest.from_function(_issue_script).run()
    first = at.session_state["picked"]

    # Act
    at.date_input(key="issue_a").set_value(dt.date(2024, 7, 2)).run()

    # Assert
    assert not at.exception
    assert first == DAYS[-1]
    assert at.session_state["picked"] == DAYS[1]
    assert at.session_state[common.ISSUE_DAY_KEY] == DAYS[1]
    assert any("Outlook for Tue Jul 02, 2024" in c.value for c in at.caption)


def test_issue_date_on_a_second_page_starts_on_the_day_picked_on_the_first():
    # Arrange
    at = AppTest.from_function(_issue_script, args=("home",)).run()
    at.date_input(key="issue_home").set_value(dt.date(2024, 7, 1)).run()
    carried = at.session_state[common.ISSUE_DAY_KEY]

    # Act
    other = AppTest.from_function(_issue_script, args=("crew",))
    other.session_state[common.ISSUE_DAY_KEY] = carried
    other.run()

    # Assert
    assert other.session_state["picked"] == dt.date(2024, 7, 1)
    assert other.date_input(key="issue_crew").value == dt.date(2024, 7, 1)


def test_issue_caption_names_the_day_and_the_morning_it_was_issued():
    # Arrange
    day = dt.date(2024, 7, 15)

    # Act
    caption = common.issue_caption(day)

    # Assert
    assert caption == "Outlook for Mon Jul 15, 2024, issued Sun Jul 14 about 10:00 ET"


# ---------------------------------------------------------------------------
# planner: the why of a circuit
# ---------------------------------------------------------------------------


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
    monkeypatch.setenv(ui_data.APP_DIR_ENV, str(folder))
    return folder


@pytest.fixture
def world_copy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fixtures_dir: Path) -> Path:
    """A writable copy of the fixture world, for tests that change a table."""
    # Arrange
    folder = tmp_path / "app"
    shutil.copytree(fixtures_dir / "app", folder)
    monkeypatch.setenv(ui_data.APP_DIR_ENV, str(folder))
    return folder


def test_why_text_joins_the_notable_facts_in_reading_order():
    # Arrange
    row = {
        "trim_overdue_yrs": 1.8,
        "tree_canopy_pct": 0.64,
        "gust_mph": 47.0,
        "ami_sags": 3,
    }

    # Act
    text = planner.why_text(row)

    # Assert
    assert text == "trim 1.8 yrs overdue · 64% canopy · 47 mph gusts forecast · 3 AMI sags in 7 d"


def test_why_text_skips_facts_that_are_not_notable_and_missing_values():
    # Arrange
    quiet = {
        "trim_overdue_yrs": 0.0,  # on time
        "tree_canopy_pct": 0.399,
        "gust_mph": 39.0,
        "share_poles_over_60": 0.1,
        "ami_sags": 0,
        "ami_signatures": float("nan"),
    }

    # Act
    text = planner.why_text(quiet)
    empty = planner.why_text({})
    junk = planner.why_text({"trim_overdue_yrs": "n/a", "gust_mph": float("inf")})

    # Assert
    assert text == planner.NO_WHY
    assert empty == planner.NO_WHY
    assert junk == planner.NO_WHY


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"tree_canopy_pct": planner.CANOPY_MIN_SHARE}, "40% canopy"),
        ({"gust_mph": planner.GUST_MIN_MPH}, "40 mph gusts forecast"),
        ({"trim_overdue_yrs": 0.05}, "trim 0.1 yrs overdue"),
        ({"share_poles_over_60": 0.31}, "31% of poles over 60 yrs"),
        ({"ami_sags": 1}, "1 AMI sag in 7 d"),
        ({"ami_signatures": 1}, "1 AMI fault signature in 7 d"),
        ({"ami_signatures": 2}, "2 AMI fault signatures in 7 d"),
    ],
)
def test_why_text_thresholds_are_inclusive_where_named(row, expected):
    # Arrange
    values = row

    # Act
    text = planner.why_text(values)

    # Assert
    assert text == expected


def test_why_text_uses_the_ami_window_length_it_is_given():
    # Arrange
    row = {"ami_sags": 2}

    # Act
    text = planner.why_text(row, window_days=14)

    # Assert
    assert text == "2 AMI sags in 14 d"


def test_why_text_adds_driver_phrases_but_not_ones_a_fact_already_says():
    # Arrange
    row = {
        "tree_canopy_pct": 0.64,
        "gust_mph": 47.0,
        "driver_1": "47 mph gusts forecast",  # same topic as the gust fact
        "driver_2": "fc1_precip_in",  # raw feature name: prettified
        "driver_3": "3 days since a storm",  # a phrase: kept as is
    }

    # Act
    text = planner.why_text(row)

    # Assert
    assert text == (
        "64% canopy · 47 mph gusts forecast · precip in (day-ahead) · 3 days since a storm"
    )


def test_why_text_without_facts_falls_back_to_the_drivers():
    # Arrange
    row = {"driver_1": "fc1_gust_max_mph", "driver_2": None, "driver_3": "  "}

    # Act
    text = planner.why_text(row)

    # Assert
    assert text == "gust max mph (day-ahead)"


def test_gust_by_county_reads_the_forecast_column_when_there_is_one():
    # Arrange
    with_gust = pd.DataFrame({"county_fips": ["26163", "26125"], "fc1_gust_max_mph": [45.0, None]})
    without = pd.DataFrame({"county_fips": ["26163"], "p_day_ahead": [0.4]})

    # Act
    found = planner.gust_by_county(with_gust)
    missing = planner.gust_by_county(without)

    # Assert
    assert found["26163"] == 45.0
    assert np.isnan(found["26125"])
    assert missing.empty


def test_ami_window_counts_stop_at_d_minus_2_and_span_the_window():
    # Arrange: one sag a day from Jun 20 to Jul 10, so a window shows exactly which days count
    days = pd.date_range("2024-06-20", "2024-07-10", freq="D")
    ami_rows = pd.DataFrame(
        {
            "circuit_id": "C001",
            "date": days,
            "sag_count": 1.0,
            "incipient_signature_count": 1.0,
        }
    )

    # Act
    counts = planner.ami_window_counts(ami_rows, dt.date(2024, 7, 8), lag_days=2, window_days=7)
    none = planner.ami_window_counts(
        ami_rows.iloc[0:0], dt.date(2024, 7, 8), lag_days=2, window_days=7
    )

    # Assert: Jun 30 to Jul 6 inclusive is 7 days; Jul 7 and 8 (after D-2) are not read
    assert list(counts.columns) == ["circuit_id", "ami_sags", "ami_signatures"]
    assert counts.loc[0, "ami_sags"] == 7
    assert counts.loc[0, "ami_signatures"] == 7
    assert none.empty


def _context_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = pd.DataFrame(
        {
            "circuit_id": ["C1", "C2"],
            "county_fips": ["26163", "26125"],
            "risk": [0.6, 0.3],
            "driver_1": ["", None],
            "driver_2": ["", None],
            "driver_3": ["", None],
        }
    )
    condition = pd.DataFrame(
        {
            "circuit_id": ["C1", "C2"],
            "n_customers": [900, 400],
            "tree_canopy_pct": [0.64, 0.10],
            "trim_overdue_yrs": [1.8, 0.0],
            "share_poles_over_60": [0.1, 0.5],
        }
    )
    county_day = pd.DataFrame({"county_fips": ["26163"], "fc1_gust_max_mph": [47.0]})
    counts = pd.DataFrame({"circuit_id": ["C1"], "ami_sags": [3.0], "ami_signatures": [0.0]})
    return rows, condition, county_day, counts


def test_with_context_adds_customers_condition_gust_ami_and_the_why():
    # Arrange
    rows, condition, county_day, counts = _context_inputs()

    # Act
    out = planner.with_context(rows, condition, county_day, counts)

    # Assert
    assert list(out["n_customers"]) == [900, 400]
    assert out.loc[0, "why"] == (
        "trim 1.8 yrs overdue · 64% canopy · 47 mph gusts forecast · 3 AMI sags in 7 d"
    )
    assert out.loc[1, "why"] == "50% of poles over 60 yrs"
    assert np.isnan(out.loc[1, "gust_mph"])


def test_with_context_keeps_columns_the_rows_already_have_and_works_without_gusts():
    # Arrange
    rows, condition, county_day, counts = _context_inputs()
    rows = rows.assign(n_customers=[5, 6], tree_canopy_pct=[0.01, 0.02])
    county_day = county_day.drop(columns="fc1_gust_max_mph")

    # Act
    out = planner.with_context(rows, condition, county_day, counts)

    # Assert
    assert list(out["n_customers"]) == [5, 6]
    assert out["gust_mph"].isna().all()
    assert "canopy" not in out.loc[0, "why"]  # the rows' own canopy (1%) wins


# ---------------------------------------------------------------------------
# planner: work areas and sweep lists
# ---------------------------------------------------------------------------


def _geo_circuits() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "circuit_id": ["A1", "A2", "B1", "C1"],
            "county_fips": ["1", "1", "2", "3"],
            "lat": [42.0, 42.01, 42.02, 43.0],
            "lon": [-83.0, -83.0, -83.0, -83.0],
            "n_customers": [100, 200, 300, 400],
        }
    )


def _geo_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "circuit_id": ["A1", "A2", "B1", "C1"],
            "risk": [0.9, 0.5, 0.4, 0.8],
            "driver_1": "",
            "driver_2": "",
            "driver_3": "",
        }
    )


def test_day_sweep_returns_the_work_points_and_the_ranked_list():
    # Arrange
    county_day = pd.DataFrame({"county_fips": ["1", "2"], "p_day_ahead": [0.8, 0.1]})

    # Act
    work, sweep = planner.day_sweep(
        _geo_frame(),
        _geo_circuits(),
        county_day,
        storm_threshold=0.5,
        risk_threshold=0.3,
        radius_miles=5.0,
    )

    # Assert: only county 1 is a work area; county 2's B1 is 1.4 miles away and risky enough
    assert set(work["county_fips"]) == {"1"}
    assert list(sweep["circuit_id"]) == ["A1", "A2", "B1"]


def test_assign_areas_keeps_a_circuit_in_its_own_work_county_else_the_nearest():
    # Arrange
    circuits = _geo_circuits()
    work = circuits.loc[
        circuits["county_fips"].isin(["1", "3"]), ["circuit_id", "lat", "lon", "county_fips"]
    ]
    sweep = circuits.loc[[0, 2, 3], ["circuit_id", "county_fips"]]  # A1, B1 and C1

    # Act
    areas = planner.assign_areas(sweep, circuits, work)
    empty = planner.assign_areas(sweep.iloc[0:0], circuits, work)

    # Assert: B1 is 0.7 miles from A2 and far from C1
    assert list(areas) == ["1", "1", "3"]
    assert empty.empty


def _area_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    county_day = pd.DataFrame(
        {
            "county_fips": ["1", "2", "3"],
            "p_day_ahead": [0.7, 0.9, 0.1],
            "customer_hours_pred": [1500.0, np.nan, 5.0],
        }
    )
    sweep = pd.DataFrame(
        {
            "rank": [1, 2, 3],
            "circuit_id": ["A1", "A2", "B1"],
            "county_fips": ["1", "1", "2"],
            "risk": [0.9, 0.5, 0.4],
            "expected_singles": [0.9, 0.5, 0.4],
            "distance_mi": [0.0, 0.0, 0.0],
            "n_customers": [100, 200, 300],
            "why": ["w1", "w2", "w3"],
            "work_area": ["1", "1", "2"],
        }
    )
    return county_day, sweep


def test_area_summary_ranks_work_areas_by_expected_singles_and_keeps_empty_ones():
    # Arrange
    county_day, sweep = _area_inputs()
    county_day.loc[len(county_day)] = ["4", 0.95, 1.0]  # a work area with no circuit to sweep

    # Act
    summary = planner.area_summary(county_day, sweep, storm_threshold=0.5)

    # Assert
    assert list(summary["county_fips"]) == ["1", "2", "4"]
    assert list(summary["circuits"]) == [2, 1, 0]
    assert summary["expected_singles"].tolist() == pytest.approx([1.4, 0.4, 0.0])


def test_area_summary_leaves_out_counties_outside_the_territory():
    # Arrange
    county_day, sweep = _area_inputs()
    county_day.loc[len(county_day)] = ["9", 0.95, 1.0]  # at risk, but no circuit of ours there

    # Act
    summary = planner.area_summary(county_day, sweep, storm_threshold=0.5, territory=["1", "2"])

    # Assert
    assert list(summary["county_fips"]) == ["1", "2"]


def test_area_table_formats_each_column_with_county_names():
    # Arrange
    county_day, sweep = _area_inputs()
    summary = planner.area_summary(county_day, sweep, storm_threshold=0.5)

    # Act
    table = planner.area_table(summary, {"1": "Wayne"})

    # Assert
    assert list(table.columns) == list(planner.AREA_COLUMNS)
    assert table.loc[0].tolist() == ["Wayne", "70%", "1,500", "2", "1.4"]
    assert table.loc[1].tolist() == ["2", "90%", "—", "1", "0.4"]


def test_sweep_frame_ranks_within_each_work_area_and_names_counties():
    # Arrange
    _, sweep = _area_inputs()

    # Act
    frame = planner.sweep_frame(sweep, {"1": "Wayne", "2": "Oakland"})

    # Assert
    assert list(frame.columns) == list(planner.EXPORT_COLUMNS)
    assert list(frame["Work area"]) == ["Wayne", "Wayne", "Oakland"]
    assert list(frame["Rank"]) == [1, 2, 1]
    assert list(frame["Customers"]) == [100, 200, 300]
    assert list(frame["Why"]) == ["w1", "w2", "w3"]


def test_sweep_frame_is_empty_with_its_columns_for_no_circuits():
    # Arrange
    _, sweep = _area_inputs()

    # Act
    frame = planner.sweep_frame(sweep.iloc[0:0], {})

    # Assert
    assert frame.empty
    assert list(frame.columns) == list(planner.EXPORT_COLUMNS)


def test_sweep_table_formats_percentages_and_drops_the_work_area():
    # Arrange
    _, sweep = _area_inputs()
    frame = planner.sweep_frame(sweep, {"1": "Wayne"})

    # Act
    table = planner.sweep_table(frame)

    # Assert
    assert list(table.columns) == list(planner.SWEEP_COLUMNS)
    assert table.loc[0].tolist() == [1, "A1", "Wayne", "100", "90%", "0.90", "0.0", "w1"]


# ---------------------------------------------------------------------------
# planner: backtest lines and settings
# ---------------------------------------------------------------------------


def _daily(model: str = "M5") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": [model, model, "M4"],
            "date": pd.to_datetime(["2024-12-30", "2025-01-02", "2025-01-02"]),
            "singles": [10.0, 10.0, 8.0],
            "captured": [6.0, 6.0, 1.0],
            "hidden_singles": [4.0, 0.0, 2.0],
            "hidden_captured": [2.0, 0.0, 1.0],
        }
    )


def test_backtest_line_reports_coverage_over_the_test_years():
    # Arrange
    daily = _daily()

    # Act
    line = planner.backtest_line(daily, "M5")

    # Assert
    assert line == (
        "In 2024–25, sweeps like this (M5 · with AMI) covered 60% of singles "
        "and 50% of the hidden ones."
    )


def test_backtest_line_handles_one_year_no_hidden_singles_and_no_rows():
    # Arrange
    one_year = _daily().iloc[[0, 2]].assign(date=pd.to_datetime(["2024-12-30", "2024-12-31"]))
    no_hidden = _daily().assign(hidden_singles=0.0)
    no_singles = _daily().assign(singles=0.0)

    # Act
    short = planner.backtest_line(one_year, "M4")
    plain = planner.backtest_line(no_hidden, "M5")
    nothing = planner.backtest_line(no_singles, "M5")
    unknown = planner.backtest_line(_daily(), "M5_cov50")

    # Assert
    assert (
        short == "In 2024, sweeps like this (M4 · without AMI) covered 13% of singles "
        "and 50% of the hidden ones."
    )
    assert plain == "In 2024–25, sweeps like this (M5 · with AMI) covered 60% of singles."
    assert nothing == ""
    assert unknown == ""


def test_actual_line_counts_singles_circuits_and_the_ones_on_the_list():
    # Arrange
    frame = pd.DataFrame({"circuit_id": ["A", "B", "C"], "n_singles": [2, np.nan, 1]})
    sweep = pd.DataFrame({"circuit_id": ["A"]})

    # Act
    line = planner.actual_line(frame, sweep, dt.date(2024, 7, 15))

    # Assert
    assert line == (
        "What actually happened on Jul 15, 2024 (synthetic): 3 singles on 2 circuits; "
        "2 of them were on the sweep list."
    )


def test_settings_helpers_read_the_config(world):
    # Arrange
    cfg = common.app_config()

    # Act
    sweep = planner.sweep_settings()
    ami_cfg = planner.ami_settings()

    # Assert
    assert sweep["risk_threshold"] == cfg.get("sweep.risk_threshold")
    assert sweep["storm_threshold"] == cfg.get("sweep.storm_threshold", sweep["risk_threshold"])
    assert sweep["cost"] == cfg.get("sweep.default_cost_per_truck_roll")
    assert ami_cfg["lag_days"] == 2
    assert ami_cfg["window_days"] == 7


def test_circuit_days_and_the_cached_frames_read_the_fixture_world(world):
    # Arrange
    day = dt.date(2024, 6, 3)
    stamp = common.data_stamp()

    # Act
    days = planner.circuit_days(stamp)
    circuits = planner.circuit_frame(day, "M5", stamp)
    county = planner.county_frame(day, stamp)
    condition = planner.condition_frame(day, stamp)
    counts = planner.ami_counts_frame(day, 2, 7, stamp)

    # Assert
    assert days[0] == dt.date(2024, 6, 1) and days[-1] == dt.date(2024, 9, 30)
    assert len(circuits) == 20 and circuits["risk"].notna().any()
    assert len(county) == 3
    assert condition["trim_overdue_yrs"].notna().any()
    assert list(counts.columns) == ["circuit_id", "ami_sags", "ami_signatures"]


# ---------------------------------------------------------------------------
# planner page
# ---------------------------------------------------------------------------

CREW_PAGE = "app/sections/crew_plan.py"
HOME_PAGE = "app/sections/home.py"
ENTRY = "app/Home.py"
STORM_DAY = dt.date(2024, 6, 3)  # all three fixture counties reach the storm threshold


def _run(path: str, day: dt.date | None = None) -> AppTest:
    at = AppTest.from_file(str(REPO_ROOT / path), default_timeout=60)
    if day is not None:
        at.session_state[common.ISSUE_DAY_KEY] = day
    return at.run()


def _text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [i.value for i in at.info]
    return "\n".join(parts)


def test_crew_plan_page_shows_work_areas_sweep_lists_and_downloads(world):
    # Arrange
    day = STORM_DAY

    # Act
    at = _run(CREW_PAGE, day)

    # Assert
    assert not at.exception
    assert at.title[0].value == "Crew Plan"
    assert at.date_input(key="issue_crew").value == day
    text = _text(at)
    assert "Work areas" in text and "Estimated savings" in text
    assert (
        "placeholder, not DTE" in text.replace("PLACEHOLDER", "placeholder")
        or "placeholder" in text
    )
    assert "sweeps like this" in text
    areas = at.dataframe[0].value
    assert list(areas.columns) == list(planner.AREA_COLUMNS)
    assert len(areas) == 3
    downloads = at.get("download_button")
    assert len(downloads) >= 2  # one per work area list plus all areas
    assert any("Download all work areas" in d.proto.label for d in downloads)


def test_crew_plan_toggles_the_model_and_ami_coverage(world):
    # Arrange
    at = _run(CREW_PAGE, STORM_DAY)

    # Act
    at.radio(key="crew_model").set_value(planner.MODEL_M4).run()
    m4 = at.radio(key="crew_coverage").disabled
    m4_text = _text(at)
    at.radio(key="crew_model").set_value(planner.MODEL_M5).run()
    at.radio(key="crew_coverage").set_value("0%").run()
    zero_text = _text(at)
    at.radio(key="crew_coverage").set_value("50%").run()

    # Assert
    assert not at.exception
    assert m4 is True
    assert "M4 uses no AMI signals" in m4_text
    assert "0% AMI coverage uses the same model as M4" in zero_text
    assert "M5 · 50% AMI" in _text(at)


def test_crew_plan_with_a_custom_cost_stops_calling_it_a_placeholder(world):
    # Arrange
    at = _run(CREW_PAGE, STORM_DAY)
    before = _text(at)

    # Act
    at.number_input(key="crew_cost").set_value(900.0).run()
    after = _text(at)

    # Assert
    assert "PLACEHOLDER" in before
    assert "your cost per truck roll" in after
    assert "Cost supplied by the user." in after


def test_crew_plan_lists_work_areas_with_nothing_to_sweep_and_caps_the_expanders(
    world, monkeypatch
):
    # Arrange
    monkeypatch.setattr(planner, "MAX_AREA_LISTS", 1)
    at = _run(CREW_PAGE, STORM_DAY)

    # Act
    at.slider(key="crew_risk").set_value(1.0).run()

    # Assert
    assert not at.exception
    assert "No circuit meets the risk and distance rules" in _text(at)
    assert "2 more work areas are in the all-areas CSV" in _text(at)


def test_crew_plan_says_so_when_no_county_reaches_the_storm_threshold(world_copy):
    # Arrange
    path = world_copy / "county_daily.parquet"
    daily = pd.read_parquet(path)
    daily["p_day_ahead"] = 0.01
    daily.to_parquet(path, index=False)

    # Act
    at = _run(CREW_PAGE, STORM_DAY)

    # Assert
    assert not at.exception
    assert "nothing to sweep" in _text(at)


def test_crew_plan_why_uses_the_county_gust_forecast_when_the_table_has_it(world_copy):
    # Arrange
    path = world_copy / "county_daily.parquet"
    daily = pd.read_parquet(path)
    daily["fc1_gust_max_mph"] = 52.0
    daily.to_parquet(path, index=False)

    # Act
    at = _run(CREW_PAGE, STORM_DAY)

    # Assert
    assert not at.exception
    csv = at.get("download_button")[-1].proto
    assert csv.label.startswith("Download all")
    tables = [d.value for d in at.dataframe]
    assert any("52 mph gusts forecast" in " ".join(t["Why"]) for t in tables if "Why" in t)


def test_crew_plan_without_circuit_risk_or_sweep_table_degrades(world_copy):
    # Arrange
    (world_copy / "sweep_daily.parquet").unlink()

    # Act
    at = _run(CREW_PAGE, STORM_DAY)
    (world_copy / "circuit_risk.parquet").unlink()
    st.cache_data.clear()
    no_risk = _run(CREW_PAGE)

    # Assert
    assert not at.exception
    assert "Sweep backtest not available yet." in _text(at)
    assert not no_risk.exception
    assert "Circuit risk not available yet." in _text(no_risk)


def test_crew_plan_without_app_data_shows_the_notice(monkeypatch, tmp_path):
    # Arrange
    monkeypatch.setenv(ui_data.APP_DIR_ENV, str(tmp_path))

    # Act
    at = _run(CREW_PAGE)

    # Assert
    assert not at.exception
    assert common.NO_DATA_MESSAGE in _text(at)


# ---------------------------------------------------------------------------
# home (Tomorrow)
# ---------------------------------------------------------------------------


def test_real_vs_synthetic_table_has_both_layers():
    # Arrange
    layers = ("Real", "Synthetic")

    # Act
    table = home.real_vs_synthetic_table()

    # Assert
    assert table.startswith("| Layer | Data | Used for |")
    assert all(f"| {layer} |" in table for layer in layers)


def test_page_links_cover_every_page_but_the_default_with_section_paths():
    # Arrange
    others = [spec for spec in common.PAGES if not spec.default]

    # Act
    links = home.page_links()

    # Assert
    assert [title for _, title, _, _ in links] == [spec.title for spec in others]
    assert all(path.startswith("sections/") and path.endswith(".py") for path, *_ in links)


def test_day_kpis_count_counties_expected_singles_sweep_and_alerts():
    # Arrange
    county_day = pd.DataFrame({"county_fips": ["1", "2", "3"], "p_day_ahead": [0.8, 0.2, np.nan]})
    alerts = pd.DataFrame({"circuit_id": ["A2", "B1"], "severity": ["high", "medium"]})

    # Act
    kpis = home.day_kpis(
        county_day,
        _geo_frame(),
        _geo_circuits(),
        alerts,
        storm_threshold=0.5,
        risk_threshold=0.45,
        radius_miles=5.0,
    )

    # Assert: county 1 is the only work area; A1 and A2 clear 45% (B1 is 40%)
    assert kpis == {
        "counties": 1.0,
        "expected_singles": pytest.approx(2.6),
        "sweep": 2.0,
        "alerts": 2.0,
    }


def test_kpi_deltas_and_their_text():
    # Arrange
    today = {"counties": 3.0, "expected_singles": 2.5, "sweep": 10.0, "alerts": 1.0}
    before = {"counties": 1.0, "expected_singles": 2.75, "sweep": 10.0, "alerts": 0.0}

    # Act
    deltas = home.kpi_deltas(today, before)
    nothing = home.kpi_deltas(today, None)

    # Assert
    assert deltas == {"counties": 2.0, "expected_singles": -0.25, "sweep": 0.0, "alerts": 1.0}
    assert [home.delta_text(k, deltas[k]) for k in home.KPI_KEYS] == ["+2", "-0.3", "0", "+1"]
    assert all(v is None for v in nothing.values())
    assert home.delta_text("counties", None) is None


def test_top_circuits_ranks_by_risk_and_explains_each_one():
    # Arrange
    rows, condition, county_day, counts = _context_inputs()
    frame = rows.assign(risk=[0.3, 0.6])
    frame = pd.concat([frame, frame.iloc[[0]].assign(circuit_id="C3", risk=np.nan)])
    condition = pd.concat([condition, condition.iloc[[0]].assign(circuit_id="C3")])

    # Act
    top = home.top_circuits(frame, condition, county_day, counts, {"26125": "Oakland"}, 7, n=2)

    # Assert
    assert list(top.columns) == list(home.TOP_COLUMNS)
    assert list(top["Circuit"]) == ["C2", "C1"]
    assert list(top["County"]) == ["Oakland", "26163"]
    assert list(top["Risk"]) == ["60%", "30%"]
    assert top.loc[1, "Why"].startswith("trim 1.8 yrs overdue")


def test_home_page_shows_the_kpis_changes_top_ten_and_links(world):
    # Arrange
    day = STORM_DAY

    # Act
    at = _run(ENTRY, day)

    # Assert
    assert not at.exception
    text = _text(at)
    labels = [m.label for m in at.metric]
    assert labels == [
        "Counties at elevated risk",
        "Expected singles",
        "Circuits to sweep",
        "AMI alerts",
    ]
    assert all(m.delta for m in at.metric)
    assert "Counties at elevated risk" in text and "AMI alerts" in text
    assert "Compared with the Jun 02 outlook" in text
    assert "What is real" in text
    top = at.dataframe[0].value
    assert list(top.columns) == list(home.TOP_COLUMNS)
    assert len(top) == home.TOP_N
    assert len(at.get("page_link")) == len(common.PAGES) - 1


def test_home_page_on_the_first_day_has_nothing_to_compare_with(world):
    # Arrange
    first = dt.date(2024, 6, 1)

    # Act
    at = _run(ENTRY, first)

    # Assert
    assert not at.exception
    assert not any(m.delta for m in at.metric)
    assert "so there is nothing to compare with" in _text(at)


def test_home_page_falls_back_to_plain_text_outside_the_navigation_bar(world):
    # Arrange
    day = STORM_DAY

    # Act
    at = _run(HOME_PAGE, day)

    # Assert
    assert not at.exception
    assert at.get("page_link") == []
    assert "**Crew Plan**: " in _text(at)


def test_home_page_without_data_or_circuit_risk_degrades(world_copy):
    # Arrange
    (world_copy / "circuit_risk.parquet").unlink()

    # Act
    no_risk = _run(HOME_PAGE)
    (world_copy / "county_daily.parquet").unlink()
    st.cache_data.clear()
    no_data = _run(HOME_PAGE)

    # Assert
    assert not no_risk.exception
    assert "Circuit risk not available yet." in _text(no_risk)
    assert not no_data.exception
    assert common.NO_DATA_MESSAGE in _text(no_data)


def test_max_frames_reads_the_setting():
    # Arrange
    configured = common.app_config().get("app.max_frames")

    # Act
    frames = common.max_frames()

    # Assert
    assert frames == int(configured)
