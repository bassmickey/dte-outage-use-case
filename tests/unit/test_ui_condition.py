"""Unit tests for the Circuit Condition page: score functions, tables, trim summary, and renders."""

from __future__ import annotations

import datetime as dt
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from outage.config import REPO_ROOT
from outage.ui.views import condition as view

pytestmark = pytest.mark.unit

FIXTURE_APP = REPO_ROOT / "tests" / "fixtures" / "app"
SECTION = "circuit_condition.py"


def _condition() -> pd.DataFrame:
    """Three circuits: one overdue and dense, one on cycle and light, one with no snapshot."""
    return pd.DataFrame(
        {
            "circuit_id": ["C1", "C2", "C3"],
            "county_fips": ["26163", "26125", "99999"],
            "lat": [42.3, 42.7, 42.9],
            "lon": [-83.2, -83.4, -82.9],
            "n_customers": [1000, 2000, 500],
            "length_mi": [10.0, 5.0, 4.0],
            "tree_canopy_pct": [0.60, 0.20, 0.50],
            "canopy_source": ["NLCD 2018", "synthetic", None],
            "years_since_trim": [7.5, 4.0, np.nan],
            "trim_overdue_yrs": [2.5, 0.0, np.nan],
            "veg_encroach_est": [0.8, 0.2, np.nan],
            "pole_age_mean": [50.0, 30.0, np.nan],
            "pole_age_p90": [80.0, 40.0, np.nan],
            "share_poles_over_60": [0.5, 0.1, np.nan],
            "transformer_age_mean": [25.0, 10.0, np.nan],
            "porcelain_cutout_share": [0.5, 0.2, np.nan],
            "sic_arrester_share": [0.5, 0.1, np.nan],
            "covered_conductor_share": [0.2, 0.1, np.nan],
            "replacements_365d": [1, 0, 0],
            "condition_date": pd.to_datetime(["2024-07-01", "2024-07-01", pd.NaT]),
        }
    )


NAMES = {"26163": "Wayne", "26125": "Oakland"}


def _vegetation() -> pd.DataFrame:
    gusts = pd.Series({"26163": 50.0, "26125": 25.0}, dtype=float)
    return view.vegetation_frame(_condition(), gusts, leaf_on=True, names=NAMES)


def _app_copy(tmp_path: Path, **edits: Callable[[pd.DataFrame], pd.DataFrame]) -> Path:
    """A copy of the fixture app folder, with tables rewritten by ``edits`` (keyed by file stem)."""
    dest = tmp_path / "app"
    shutil.copytree(FIXTURE_APP, dest)
    for stem, edit in edits.items():
        path = dest / f"{stem}.parquet"
        edit(pd.read_parquet(path)).to_parquet(path, index=False)
    return dest


def _run_section(monkeypatch: pytest.MonkeyPatch, app_dir: Path) -> AppTest:
    monkeypatch.setenv("OUTAGE_APP_DIR", str(app_dir))
    return AppTest.from_file(str(REPO_ROOT / "app" / "sections" / SECTION), default_timeout=60)


def _info_texts(at: AppTest) -> list[str]:
    return [element.value for element in at.info]


def _subheaders(at: AppTest) -> list[str]:
    return [element.value for element in at.subheader]


# ---------------------------------------------------------------------------
# Wind, vegetation and equipment scores
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("gust", "leaf_on", "expected"),
    [
        (50.0, True, 1.0),  # full gust in leaf-on season
        (37.5, True, 0.75),  # halfway between the floor and the full gust
        (25.0, True, 0.5),  # at the floor the wind term is zero
        (10.0, True, 0.5),  # below the floor it stays at the base
        (80.0, True, 1.0),  # above the full gust it is capped
        (60.0, False, 0.5),  # off-season the gust does not count
        (np.nan, True, 0.5),  # no forecast gust means the base factor
    ],
)
def test_wind_factor_scales_the_gust_in_leaf_on_season(gust, leaf_on, expected):
    # Arrange
    gusts = pd.Series([gust], dtype=float)

    # Act
    factor = view.wind_factor(gusts, leaf_on)

    # Assert
    assert factor.iloc[0] == pytest.approx(expected)


def test_vegetation_score_is_regrowth_times_canopy_times_wind():
    # Arrange
    veg = pd.Series([0.8, 0.8, 1.5, np.nan, 0.8])
    canopy = pd.Series([0.6, 1.5, 0.6, 0.6, np.nan])  # 0-1 shares
    wind = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0])

    # Act
    score = view.vegetation_score(veg, canopy, wind)

    # Assert
    assert score.iloc[0] == pytest.approx(0.48)  # 0.8 x 0.6 x 1.0
    assert score.iloc[1] == pytest.approx(0.8)  # a canopy share above 1 is capped at 1
    assert score.iloc[2] == pytest.approx(0.6)  # regrowth above 1 is capped at 1
    assert np.isnan(score.iloc[3])  # no regrowth index
    assert np.isnan(score.iloc[4])  # no canopy value


def test_equipment_score_is_the_weighted_mean_of_capped_components():
    # Arrange
    frame = pd.DataFrame(
        {
            "pole_age_p90": [80.0, 200.0, 40.0],
            "share_poles_over_60": [0.5, 0.0, 0.0],
            "porcelain_cutout_share": [0.5, 0.0, 0.0],
            "sic_arrester_share": [0.5, 0.0, 0.0],
            "transformer_age_mean": [25.0, 0.0, 0.0],
        }
    )

    # Act
    score = view.equipment_score(frame)

    # Assert
    # Row 0: 0.25 x 1.0 + 0.25 x 0.5 + 0.20 x 0.5 + 0.15 x 0.5 + 0.15 x 0.5 = 0.625
    assert score.iloc[0] == pytest.approx(0.625)
    # Row 1: the 90th percentile pole age above the cap counts as 1, the rest are 0.
    assert score.iloc[1] == pytest.approx(0.25)


def test_equipment_score_rescales_when_a_component_is_missing():
    # Arrange
    frame = pd.DataFrame(
        {
            "pole_age_p90": [80.0],
            "share_poles_over_60": [0.5],
            "porcelain_cutout_share": [0.5],
            "sic_arrester_share": [0.5],
            "transformer_age_mean": [np.nan],
        }
    )

    # Act
    score = view.equipment_score(frame)

    # Assert
    # Without transformers the weights total 0.85: (0.25 + 0.125 + 0.10 + 0.075) / 0.85
    assert score.iloc[0] == pytest.approx(0.55 / 0.85)


def test_equipment_score_is_nan_with_no_equipment_at_all():
    # Arrange
    frame = _condition().iloc[[2]]

    # Act
    score = view.equipment_score(frame)

    # Assert
    assert np.isnan(score.iloc[0])


def test_overdue_bucket_uses_right_closed_bins_and_keeps_missing_missing():
    # Arrange
    years = pd.Series([0.0, 0.5, 1.0, 1.5, 2.5, np.nan])

    # Act
    buckets = view.overdue_bucket(years).astype(object).tolist()

    # Assert
    assert buckets[:5] == [
        "On cycle",
        "Up to 1 yr overdue",
        "Up to 1 yr overdue",
        "1 to 2 yrs overdue",
        "Over 2 yrs overdue",
    ]
    assert pd.isna(buckets[5])


@pytest.mark.parametrize(
    ("day", "months", "expected"),
    [
        (dt.date(2024, 7, 15), (5, 6, 7, 8, 9, 10), True),
        (dt.date(2024, 12, 1), (5, 6, 7, 8, 9, 10), False),
        (dt.date(2024, 5, 1), [5], True),
    ],
)
def test_leaf_on_checks_the_configured_months(day, months, expected):
    # Arrange
    # (day and configured leaf-on months come from the parameters)

    # Act
    flag = view.leaf_on(day, months)

    # Assert
    assert flag is expected


def test_forecast_gusts_reads_the_gust_column_by_county():
    # Arrange
    daily = pd.DataFrame(
        {"county_fips": ["26163", "26125"], view.GUST_COLUMN: [41.0, 33.5]},
    )

    # Act
    gusts = view.forecast_gusts(daily)

    # Assert
    assert gusts.to_dict() == {"26163": 41.0, "26125": 33.5}


def test_forecast_gusts_is_empty_when_the_table_does_not_carry_the_gust():
    # Arrange
    daily = pd.DataFrame({"county_fips": ["26163"], "p_day_ahead": [0.2]})

    # Act
    gusts = view.forecast_gusts(daily)

    # Assert
    assert gusts.empty


def test_forecast_days_are_sorted_and_distinct():
    # Arrange
    daily = pd.DataFrame(
        {"date": pd.to_datetime(["2024-07-02", "2024-07-01", "2024-07-02"])},
    )

    # Act
    days = view.forecast_days(daily)

    # Assert
    assert days == [dt.date(2024, 7, 1), dt.date(2024, 7, 2)]


# ---------------------------------------------------------------------------
# Frames and ranking
# ---------------------------------------------------------------------------


def test_vegetation_frame_adds_county_gust_wind_and_score():
    # Arrange
    gusts = pd.Series({"26163": 50.0}, dtype=float)

    # Act
    frame = view.vegetation_frame(_condition(), gusts, leaf_on=True, names=NAMES)

    # Assert
    assert frame["county"].tolist() == ["Wayne", "Oakland", "99999"]  # FIPS when unnamed
    assert frame["gust_mph"].iloc[0] == 50.0
    assert np.isnan(frame["gust_mph"].iloc[1])
    assert frame["wind_factor"].tolist()[:2] == [1.0, 0.5]
    assert frame["veg_score"].iloc[0] == pytest.approx(0.8 * 0.6 * 1.0)


def test_equipment_frame_adds_county_and_score_without_touching_the_input():
    # Arrange
    condition = _condition()

    # Act
    frame = view.equipment_frame(condition, NAMES)

    # Assert
    assert "county" not in condition.columns
    assert frame["county"].tolist() == ["Wayne", "Oakland", "99999"]
    assert frame["equip_score"].iloc[0] == pytest.approx(0.625)


def test_ranked_puts_the_highest_score_first_and_unscored_last():
    # Arrange
    frame = pd.DataFrame(
        {
            "circuit_id": ["B", "A", "C", "D"],
            "score": [0.3, 0.3, np.nan, 0.9],
        }
    )

    # Act
    ordered = view.ranked(frame, "score")

    # Assert
    assert ordered["circuit_id"].tolist() == ["D", "A", "B", "C"]  # ties by circuit id


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def test_vegetation_table_ranks_scored_circuits_and_rounds_for_display():
    # Arrange
    frame = _vegetation()

    # Act
    table = view.vegetation_table(frame)

    # Assert
    assert list(table.columns) == list(view.VEGETATION_COLUMNS)
    assert table["Circuit"].tolist() == ["C1", "C2", "C3"]
    assert table["Rank"].tolist()[:2] == [1, 2]
    assert pd.isna(table["Rank"].iloc[2])  # no condition record, not ranked
    assert table["Canopy (%)"].tolist()[:2] == [60, 20]
    assert table["Forecast gust (mph)"].iloc[0] == 50
    assert table["Forecast gust (mph)"].iloc[1] == 25
    assert pd.isna(table["Forecast gust (mph)"].iloc[2])
    assert table["Canopy source"].tolist() == ["NLCD 2018", "synthetic", ""]
    assert table["Score"].iloc[0] == pytest.approx(0.48)


def test_vegetation_table_is_empty_with_its_columns_for_no_circuits():
    # Arrange
    empty = _vegetation().iloc[0:0]

    # Act
    table = view.vegetation_table(empty)

    # Assert
    assert table.empty
    assert list(table.columns) == list(view.VEGETATION_COLUMNS)


def test_equipment_table_shows_shares_as_percent_and_ranks():
    # Arrange
    frame = view.equipment_frame(_condition(), NAMES)

    # Act
    table = view.equipment_table(frame)

    # Assert
    assert list(table.columns) == list(view.EQUIPMENT_COLUMNS)
    assert table["Circuit"].iloc[0] == "C1"
    assert table["Porcelain cutouts (%)"].iloc[0] == 50
    assert table["Poles over 60 yrs (%)"].iloc[1] == 10
    assert table["Customers"].tolist() == [1000, 2000, 500]
    assert pd.isna(table["Rank"].iloc[2])


def test_equipment_table_is_empty_with_its_columns_for_no_circuits():
    # Arrange
    frame = view.equipment_frame(_condition().iloc[0:0], NAMES)

    # Act
    table = view.equipment_table(frame)

    # Assert
    assert table.empty
    assert list(table.columns) == list(view.EQUIPMENT_COLUMNS)


# ---------------------------------------------------------------------------
# Trim backlog
# ---------------------------------------------------------------------------


def test_trim_summary_counts_overdue_circuits_and_their_miles():
    # Arrange
    frame = _condition()

    # Act
    summary = view.trim_summary(frame)

    # Assert
    assert summary["known"] == 2  # the third circuit has no cycle trim on record
    assert summary["overdue"] == 1
    assert summary["overdue_miles"] == pytest.approx(10.0)
    assert summary["total_miles"] == pytest.approx(19.0)
    assert summary["median_overdue_yrs"] == pytest.approx(2.5)


def test_trim_summary_has_no_median_when_nothing_is_overdue():
    # Arrange
    frame = _condition().assign(trim_overdue_yrs=[0.0, 0.0, np.nan])

    # Act
    summary = view.trim_summary(frame)

    # Assert
    assert summary["overdue"] == 0
    assert summary["median_overdue_yrs"] is None


def test_trim_cards_format_each_value_with_its_sub_line():
    # Arrange
    summary = {
        "known": 20,
        "overdue": 12,
        "overdue_miles": 159.8,
        "total_miles": 244.0,
        "median_overdue_yrs": 1.43,
    }

    # Act
    cards = view.trim_cards(summary)

    # Assert
    assert cards[0] == ("Circuits overdue", "12", "of 20 with a cycle trim on record")
    assert cards[1] == ("Overdue miles", "160", "of 244 circuit miles")
    assert cards[2][1] == "1.4"


def test_trim_distribution_counts_every_bucket_in_order_and_fills_empty_ones():
    # Arrange
    frame = _condition()

    # Act
    table = view.trim_distribution(frame)

    # Assert
    assert list(table.columns) == list(view.TRIM_COLUMNS)
    assert table["Overdue"].tolist() == list(view.TRIM_BUCKETS)
    assert table["Circuits"].tolist() == [1, 0, 0, 1]
    assert table["Miles"].tolist() == [5.0, 0.0, 0.0, 10.0]


def test_trim_distribution_has_zero_rows_for_an_empty_frame():
    # Arrange
    frame = _condition().iloc[0:0]

    # Act
    table = view.trim_distribution(frame)

    # Assert
    assert table["Circuits"].tolist() == [0, 0, 0, 0]


def test_trim_figure_has_one_bar_per_bucket_with_the_counts():
    # Arrange
    distribution = view.trim_distribution(_condition())

    # Act
    fig = view.trim_figure(distribution)

    # Assert
    assert isinstance(fig, go.Figure)
    assert list(fig.data[0].x) == list(view.TRIM_BUCKETS)
    assert list(fig.data[0].y) == [1, 0, 0, 1]


def test_leaf_months_come_from_settings_and_default_when_missing(monkeypatch):
    # Arrange
    class _Cfg:
        def get(self, key, default=None):
            return [5, 6] if key == "features.leaf_on_months" else default

    monkeypatch.setattr(view.common, "app_config", lambda: _Cfg())

    # Act
    months = view.leaf_months()

    # Assert
    assert months == [5, 6]


# ---------------------------------------------------------------------------
# Renders (AppTest)
# ---------------------------------------------------------------------------


def _map_block_script() -> None:
    # Run by AppTest: _map_block draws a chart or a notice, so it needs a script run.
    import streamlit as st

    from outage.ui.views import condition as view_condition

    frame = st.session_state["frame"]
    view_condition._map_block(
        frame,
        "veg_score",
        view_condition.VEG_HOVER,
        view_condition.VEG_LABELS,
        "white-bg",
        ".1f",
    )


def test_map_block_draws_the_scored_circuits_and_notes_the_rest():
    # Arrange
    frame = _vegetation()
    at = AppTest.from_function(_map_block_script, default_timeout=60)
    at.session_state["frame"] = frame

    # Act
    at.run()

    # Assert
    assert not at.exception
    assert len(at.get("plotly_chart")) == 1
    assert any("without a condition record" in t for t in [c.value for c in at.caption])


def test_map_block_says_so_when_no_circuit_can_be_drawn(monkeypatch):
    # Arrange
    frame = _vegetation().assign(veg_score=np.nan)
    at = AppTest.from_function(_map_block_script, default_timeout=60)
    at.session_state["frame"] = frame

    # Act
    at.run()

    # Assert
    assert not at.exception
    assert _info_texts(at) == ["No circuit has a score and a location to map on this day."]


def test_condition_page_renders_on_the_fixture_world(monkeypatch):
    # Arrange
    at = _run_section(monkeypatch, FIXTURE_APP)

    # Act
    at.run()

    # Assert
    assert not at.exception
    assert "Vegetation: overdue trims under dense canopy, in wind" in _subheaders(at)
    assert "Aged equipment: poles, transformers, cutouts and arresters" in _subheaders(at)
    assert "Trim backlog" in _subheaders(at)
    assert len(at.dataframe) == 2
    assert not any("not in the app tables yet" in t for t in _info_texts(at))


def test_condition_page_notes_a_missing_gust_column(monkeypatch, tmp_path):
    # Arrange
    app = _app_copy(tmp_path, county_daily=lambda d: d.drop(columns=["fc1_gust_max_mph"]))
    at = _run_section(monkeypatch, app)

    # Act
    at.run()

    # Assert
    assert not at.exception
    assert "Vegetation: overdue trims under dense canopy, in wind" in _subheaders(at)
    assert "Aged equipment: poles, transformers, cutouts and arresters" in _subheaders(at)
    assert "Trim backlog" in _subheaders(at)
    assert len(at.dataframe) == 2
    assert any("not in the app tables yet" in t for t in _info_texts(at))


def test_condition_page_uses_the_gust_when_the_county_table_carries_it(monkeypatch, tmp_path):
    # Arrange
    app = _app_copy(
        tmp_path,
        county_daily=lambda d: d.assign(fc1_gust_max_mph=np.linspace(20.0, 60.0, len(d))),
    )
    at = _run_section(monkeypatch, app)

    # Act
    at.run()

    # Assert
    assert not at.exception
    assert not any("not in the app tables yet" in t for t in _info_texts(at))
    assert len(at.dataframe) == 2


def test_condition_page_can_open_on_another_day(monkeypatch):
    # Arrange
    at = _run_section(monkeypatch, FIXTURE_APP)
    at.run()

    # Act
    at.date_input(key="issue_condition").set_value(dt.date(2024, 7, 15)).run()

    # Assert
    assert not at.exception
    assert any("Outlook for Mon Jul 15, 2024" in c.value for c in at.caption)


def test_condition_page_says_the_data_is_missing_when_the_condition_table_is_empty(
    monkeypatch, tmp_path
):
    # Arrange
    app = _app_copy(tmp_path, condition=lambda d: d.iloc[0:0])
    at = _run_section(monkeypatch, app)

    # Act
    at.run()

    # Assert
    assert not at.exception
    assert _info_texts(at) == ["Circuit condition not available yet."]


def test_condition_page_says_so_when_no_snapshot_is_on_or_before_the_day(monkeypatch, tmp_path):
    # Arrange
    app = _app_copy(tmp_path, condition=lambda d: d.assign(date=pd.Timestamp("2025-01-01")))
    at = _run_section(monkeypatch, app)

    # Act
    at.run()

    # Assert
    assert not at.exception
    assert _info_texts(at) == ["Circuit condition snapshot for this day not available yet."]


def test_condition_page_says_so_when_the_county_table_has_no_days(monkeypatch, tmp_path):
    # Arrange
    app = _app_copy(tmp_path, county_daily=lambda d: d.iloc[0:0])
    at = _run_section(monkeypatch, app)

    # Act
    at.run()

    # Assert
    assert not at.exception
    assert _info_texts(at) == ["Circuit condition not available yet."]
