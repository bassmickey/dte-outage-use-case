"""Unit tests for outage.ui.charts (plotly figures for the pages; inputs built inline)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from outage.ui.charts import (
    ami_timeline,
    coverage_bar,
    pretty_feature,
    skill_gauge_text,
    statewide_line,
    waveform_pair,
)
from outage.ui.format import PALETTE

pytestmark = pytest.mark.unit

SKILL_SUB = "of the perfect-forecast gain kept with day-ahead forecasts (PR-AUC, vs climatology)"

AMI = pd.DataFrame(
    {
        "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "momentary_count": [4, 0, 2],
        "sag_count": [1, 0, 3],
        "voltage_std_pu": [0.01, 0.02, 0.015],
        "n_singles": [0, 2, 0],
    }
)

NORMAL = pd.DataFrame({"t_ms": [0, 1, 2], "voltage_pu": [1.0, 0.99, 1.0]})
EVENT = pd.DataFrame({"t_ms": [0, 1, 2], "voltage_pu": [1.0, 0.65, 0.7]})

COVERAGE = pd.DataFrame(
    {
        "year": [2022, 2023, 2024],
        "coverage": pd.array([0.94, None, 0.5], dtype="Float64"),
        "eaglei_rows": pd.array([940, 120, 500], dtype="Int64"),
    }
)


def _no_data_figs():
    return [
        lambda: statewide_line(None),
        lambda: statewide_line(pd.DataFrame(columns=["ts_local", "customers_out"])),
        lambda: ami_timeline(None),
        lambda: waveform_pair(None, EVENT),
        lambda: waveform_pair(NORMAL, pd.DataFrame(columns=["t_ms", "voltage_pu"])),
        lambda: coverage_bar(None),
    ]


@pytest.mark.parametrize("build", _no_data_figs())
def test_every_chart_shows_no_data_note_and_no_traces_when_input_is_empty(build):
    # Arrange
    make_figure = build

    # Act
    fig = make_figure()

    # Assert
    assert len(fig.data) == 0
    assert [a.text for a in fig.layout.annotations] == ["No data"]


def test_statewide_line_plots_actual_series_with_axis_title():
    # Arrange
    hourly = pd.DataFrame(
        {"ts_local": ["2024-07-01 00:00", "2024-07-01 01:00"], "customers_out": [100.0, 250.0]}
    )

    # Act
    fig = statewide_line(hourly, title="Statewide test")

    # Assert
    assert len(fig.data) == 1
    trace = fig.data[0]
    assert trace.type == "scatter"
    assert trace.name == "Actual"
    assert list(trace.y) == [100.0, 250.0]
    assert trace.line.color == PALETTE["actual"]
    assert fig.layout.title.text == "Statewide test"
    assert fig.layout.yaxis.title.text == "Customers out"
    assert fig.layout.showlegend is False


def test_statewide_line_uses_ts_hour_when_ts_local_is_absent():
    # Arrange
    hourly = pd.DataFrame(
        {
            "ts_hour": pd.to_datetime(["2024-07-01 00:00", "2024-07-01 01:00"]),
            "customers_out": [10.0, 20.0],
        }
    )

    # Act
    fig = statewide_line(hourly)

    # Assert
    assert list(fig.data[0].x) == list(hourly["ts_hour"])
    assert fig.layout.title.text == "Statewide customers out"


def test_pretty_feature_strips_prefixes_and_tags_the_source():
    # Arrange
    cases = {
        "fc1_gust_max_mph": "gust max mph (day-ahead)",
        "fc2_precip_in": "precip in (two-day)",
        "obs_precip_7d_in": "precip 7d in (observed)",
        "w_gust_max_mph": "gust max mph",
        "leaf_on": "leaf on",
        "obs_fzra_hrs": "fzra hrs (observed)",
        "": "",
    }

    # Act
    results = {name: pretty_feature(name) for name in cases}

    # Assert
    assert results == cases


def test_ami_timeline_has_bars_spread_line_and_single_markers_on_top_row():
    # Arrange
    expected_names = ["Momentaries", "Sags", "Voltage spread (pu)", "Actual single"]

    # Act
    fig = ami_timeline(AMI)

    # Assert
    assert [t.name for t in fig.data] == expected_names
    marker = fig.data[3]
    assert marker.marker.symbol == "x"
    assert marker.marker.color == PALETTE["singles"]
    assert list(marker.x) == ["2024-01-02"]
    assert list(marker.y) == [pytest.approx(5.5)]
    assert fig.data[0].yaxis == "y"
    assert fig.data[2].yaxis == "y2"
    assert fig.layout.barmode == "stack"
    assert fig.layout.yaxis.title.text == "Events per day"
    assert fig.layout.yaxis2.title.text == "Voltage spread (pu)"


def test_ami_timeline_without_single_days_has_no_marker_trace():
    # Arrange
    quiet = AMI.assign(n_singles=[0, None, 0])

    # Act
    fig = ami_timeline(quiet)

    # Assert
    assert [t.name for t in fig.data] == ["Momentaries", "Sags", "Voltage spread (pu)"]


def test_ami_timeline_marker_height_falls_back_to_one_when_no_events_occurred():
    # Arrange
    silent = AMI.assign(momentary_count=[0, 0, 0], sag_count=[0, 0, 0], n_singles=[1, 0, 0])

    # Act
    fig = ami_timeline(silent)

    # Assert
    marker = fig.data[3]
    assert list(marker.y) == [1.0]
    assert list(marker.x) == ["2024-01-01"]


def test_waveform_pair_titles_panels_from_event_kind_and_links_axes():
    # Arrange
    event = EVENT.assign(kind="Voltage sag")

    # Act
    fig = waveform_pair(NORMAL, event)

    # Assert
    assert [t.name for t in fig.data] == ["Normal", "Voltage sag"]
    assert [a.text for a in fig.layout.annotations] == ["Normal", "Voltage sag"]
    assert fig.data[0].xaxis == "x"
    assert fig.data[1].xaxis == "x2"
    assert fig.layout.xaxis.title.text == "Time (ms)"
    assert fig.layout.xaxis2.title.text == "Time (ms)"
    assert fig.layout.yaxis.title.text == "Voltage (pu)"


@pytest.mark.parametrize(
    "event",
    [EVENT, EVENT.assign(kind=[None, None, None])],
    ids=["no-kind-column", "all-null-kind"],
)
def test_waveform_pair_falls_back_to_flagged_event_title(event):
    # Arrange
    frame = event

    # Act
    fig = waveform_pair(NORMAL, frame)

    # Assert
    assert fig.layout.annotations[1].text == "Flagged event"
    assert fig.data[1].name == "Flagged event"


def test_waveform_pair_annotates_metrics_on_each_panel_with_formatted_values():
    # Arrange
    metrics = {
        "normal": {"rms_pu": 0.998, "sag_depth_pu": 0.0, "thd_pct": 2.04, "duration_ms": 0},
        "event": {"rms_pu": 0.71, "sag_depth_pu": 0.35, "thd_pct": 4.1, "duration_ms": 120},
    }

    # Act
    fig = waveform_pair(NORMAL, EVENT.assign(kind="Sag"), metrics)

    # Assert
    by_text = {a.text: a for a in fig.layout.annotations}
    normal_note = by_text["RMS 1.00 pu · sag 0.00 pu · THD 2.0% · 0 ms"]
    event_note = by_text["RMS 0.71 pu · sag 0.35 pu · THD 4.1% · 120 ms"]
    assert normal_note.xref == "x domain"
    assert event_note.xref == "x2 domain"
    assert normal_note.yref == "y domain"
    assert event_note.yref == "y2 domain"


def test_waveform_pair_annotates_only_the_panel_with_metrics_and_shows_dashes_for_gaps():
    # Arrange
    metrics = {"event": {}}

    # Act
    fig = waveform_pair(NORMAL, EVENT, metrics)

    # Assert
    notes = [a.text for a in fig.layout.annotations if a.text.startswith("RMS")]
    assert notes == ["RMS — pu · sag — pu · THD —% · — ms"]


def test_coverage_bar_labels_each_year_with_coverage_or_not_available():
    # Arrange
    expected_labels = ["cov 94%", "cov n/a", "cov 50%"]

    # Act
    fig = coverage_bar(COVERAGE)

    # Assert
    trace = fig.data[0]
    assert list(trace.x) == ["2022", "2023", "2024"]
    assert list(trace.y) == [940.0, 120.0, 500.0]
    assert list(trace.text) == expected_labels
    assert fig.layout.yaxis.title.text == "EAGLE-I rows (Michigan)"
    assert fig.layout.showlegend is False


def test_skill_gauge_text_formats_retained_pr_auc_with_explanation():
    # Arrange
    skill = {"pr_auc": 0.6234, "brier": 0.5}

    # Act
    value, sub = skill_gauge_text(skill)

    # Assert
    assert value == "62%"
    assert sub == SKILL_SUB


@pytest.mark.parametrize(
    "skill",
    [None, {}, {"pr_auc": None}, {"pr_auc": np.nan}, {"pr_auc": float("inf")}],
    ids=["none", "empty", "null", "nan", "inf"],
)
def test_skill_gauge_text_returns_placeholder_when_not_available(skill):
    # Arrange
    value_in = skill

    # Act
    result = skill_gauge_text(value_in)

    # Assert
    assert result == ("—", "not available yet")


def test_ami_timeline_stacks_incipient_signatures_and_raises_the_markers_over_them():
    # Arrange
    with_signatures = AMI.assign(incipient_signature_count=[0, 4, 1])

    # Act
    fig = ami_timeline(with_signatures)

    # Assert
    names = [t.name for t in fig.data]
    assert names[:3] == ["Momentaries", "Sags", "Incipient-fault signatures"]
    assert fig.data[2].yaxis == "y"
    assert list(fig.data[2].y) == [0, 4, 1]
    marker = fig.data[names.index("Actual single")]
    assert marker.y[0] > max(fig.data[2].y)
