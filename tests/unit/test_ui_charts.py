"""Unit tests for outage.ui.charts (plotly figures for the pages; inputs built inline)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from outage.ui.charts import (
    ami_timeline,
    capture_chart,
    coverage_bar,
    pretty_feature,
    reliability_chart,
    scenario_bars,
    shap_bar,
    skill_gauge_text,
    statewide_line,
    tail_scatter,
    waveform_pair,
)
from outage.ui.format import PALETTE

pytestmark = pytest.mark.unit

SKILL_SUB = "of the perfect-forecast gain kept with day-ahead forecasts (PR-AUC, vs climatology)"

M1 = {
    "A_perfect": {"pr_auc": 0.812, "brier": 0.05},
    "B_day_ahead": {"pr_auc": 0.5, "brier": 0.07},
    "C_two_day": {"pr_auc": 0.41, "brier": 0.09},
    "D_mismatch": {"pr_auc": 0.3, "brier": 0.12},
    "baselines": {
        "climatology": {"pr_auc": 0.2, "brier": 0.15},
        "persistence": {"pr_auc": 0.1, "brier": 0.2},
    },
}

BINS = [
    {"bin_lower": 0.0, "bin_upper": 0.5, "mean_pred": 0.2, "obs_rate": 0.1, "count": 50},
    {"bin_lower": 0.5, "bin_upper": 1.0, "mean_pred": 0.8, "obs_rate": 0.6, "count": 20},
]

CIRCUIT = {
    "M4": {
        "capture": {"top_1pct": 0.1, "top_5pct": 0.3, "top_10pct": 0.5},
        "capture_hidden": {"top_1pct": 0.05, "top_5pct": 0.2, "top_10pct": 0.4},
    },
    "M5": {
        "capture": {"top_1pct": 0.2, "top_5pct": 0.5, "top_10pct": 0.7},
        "capture_hidden": {"top_1pct": 0.1, "top_5pct": 0.35, "top_10pct": 0.6},
    },
    "M5_cov50": {"capture": {"top_1pct": 0.15, "top_5pct": 0.4, "top_10pct": 0.6}},
}

RECORDS = [
    {"feature": "w_gust_max_mph", "mean_abs_shap": 0.2},
    {"feature": "fc1_gust_max_mph", "mean_abs_shap": 0.5},
    {"feature": "leaf_on", "mean_abs_shap": 0.1},
    {"feature": "obs_precip_7d_in", "mean_abs_shap": 0.3},
]

TAIL = pd.DataFrame(
    {
        "county_fips": ["26001", "26003", "26005"],
        "tail_hours": [1.0, 3.0, 6.0],
        "tail_pred": [1.5, 2.5, 5.0],
        "peak_customers_out": [100.0, 400.0, 0.0],
    }
)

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
        lambda: scenario_bars(None),
        lambda: scenario_bars({"A_perfect": {"brier": 0.1}}, metric="pr_auc"),
        lambda: reliability_chart({}),
        lambda: reliability_chart(None),
        lambda: reliability_chart({"M4": []}),
        lambda: reliability_chart({"bad": [{"mean_pred": None, "obs_rate": None, "count": 1}]}),
        lambda: capture_chart({}),
        lambda: capture_chart(None, hidden=True),
        lambda: capture_chart({"M4": None, "M5": {}}),
        lambda: shap_bar([]),
        lambda: shap_bar(None, title="Drivers"),
        lambda: shap_bar([{"feature": "x", "mean_abs_shap": np.nan}]),
        lambda: shap_bar(RECORDS, top=0),
        lambda: tail_scatter(None),
        lambda: tail_scatter(pd.DataFrame(columns=["tail_hours", "tail_pred"])),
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


def test_scenario_bars_orders_six_bars_with_palette_colors_and_labels():
    # Arrange
    expected_labels = [
        "Perfect forecast",
        "Day-ahead",
        "Two days ahead",
        "Obs-trained, fed forecast",
        "Climatology",
        "Persistence",
    ]
    expected_colors = [
        PALETTE["A_perfect"],
        PALETTE["B_day_ahead"],
        PALETTE["C_two_day"],
        PALETTE["D_mismatch"],
        PALETTE["baseline"],
        PALETTE["baseline"],
    ]

    # Act
    fig = scenario_bars(M1)

    # Assert
    assert len(fig.data) == 1
    trace = fig.data[0]
    assert list(trace.x) == expected_labels
    assert list(trace.y) == [0.812, 0.5, 0.41, 0.3, 0.2, 0.1]
    assert list(trace.marker.color) == expected_colors
    assert list(trace.text) == ["0.812", "0.500", "0.410", "0.300", "0.200", "0.100"]
    assert fig.layout.yaxis.title.text == "PR-AUC"


def test_scenario_bars_uses_requested_metric_and_its_label():
    # Arrange
    metric = "brier"

    # Act
    fig = scenario_bars(M1, metric=metric)

    # Assert
    assert list(fig.data[0].y) == [0.05, 0.07, 0.09, 0.12, 0.15, 0.2]
    assert fig.layout.yaxis.title.text == "Brier score"


def test_scenario_bars_skips_missing_entries_and_unknown_metric_keeps_its_name():
    # Arrange
    partial = {
        "A_perfect": {"pr_auc": 0.8, "f1": 0.4},
        "B_day_ahead": {"pr_auc": np.nan, "f1": 0.3},
        "baselines": {"climatology": {"pr_auc": 0.2, "f1": 0.1}},
    }

    # Act
    fig = scenario_bars(partial, metric="f1")

    # Assert
    assert list(fig.data[0].x) == ["Perfect forecast", "Day-ahead", "Climatology"]
    assert fig.layout.yaxis.title.text == "f1"


def test_scenario_bars_with_no_baselines_key_plots_scenarios_only():
    # Arrange
    no_baselines = {"A_perfect": {"pr_auc": 0.8}}

    # Act
    fig = scenario_bars(no_baselines)

    # Assert
    assert list(fig.data[0].x) == ["Perfect forecast"]


def test_reliability_chart_draws_diagonal_first_then_one_trace_per_curve():
    # Arrange
    curves = {"M5": BINS, "M4": BINS[:1]}

    # Act
    fig = reliability_chart(curves)

    # Assert
    assert len(fig.data) == 3
    diagonal = fig.data[0]
    assert diagonal.name == "Perfect calibration"
    assert diagonal.line.dash == "dash"
    assert list(diagonal.x) == [0, 1]
    assert list(diagonal.y) == [0, 1]
    m5 = fig.data[1]
    assert m5.name == "M5"
    assert m5.line.color == PALETTE["M5"]
    assert list(m5.x) == [0.2, 0.8]
    assert list(m5.y) == [0.1, 0.6]
    assert list(m5.customdata) == [50, 20]
    assert fig.data[2].name == "M4"
    assert list(fig.layout.xaxis.range) == [0, 1]
    assert fig.layout.xaxis.title.text == "Predicted probability"
    assert fig.layout.yaxis.title.text == "Observed frequency"


def test_reliability_chart_drops_incomplete_bins_and_uses_fallback_colors_for_unknown_names():
    # Arrange
    incomplete = BINS + [
        {"mean_pred": None, "obs_rate": 0.3, "count": 4},
        {"mean_pred": 0.5, "obs_rate": np.nan, "count": 4},
    ]
    curves = {"custom": incomplete, "other": BINS}

    # Act
    fig = reliability_chart(curves)

    # Assert
    custom, other = fig.data[1], fig.data[2]
    assert len(custom.x) == 2
    assert custom.line.color == "#E5E7EB"
    assert other.line.color == "#F87171"


def test_capture_chart_draws_three_models_in_order_with_percent_axis():
    # Arrange
    expected_names = ["M4 · no AMI", "M5 · AMI", "M5 · 50% AMI"]

    # Act
    fig = capture_chart(CIRCUIT)

    # Assert
    assert [t.name for t in fig.data] == expected_names
    assert list(fig.data[0].x) == ["Top 1%", "Top 5%", "Top 10%"]
    assert list(fig.data[1].y) == [0.2, 0.5, 0.7]
    assert fig.data[0].marker.color == PALETTE["M4"]
    assert fig.data[1].marker.color == PALETTE["M5"]
    assert fig.data[2].marker.color == PALETTE["M5_cov50"]
    assert fig.layout.barmode == "group"
    assert fig.layout.yaxis.tickformat == ".0%"
    assert fig.layout.yaxis.title.text == "Share of singles captured"


def test_capture_chart_hidden_uses_capture_hidden_and_skips_models_without_it():
    # Arrange
    expected_names = ["M4 · no AMI", "M5 · AMI"]

    # Act
    fig = capture_chart(CIRCUIT, hidden=True)

    # Assert
    assert [t.name for t in fig.data] == expected_names
    assert list(fig.data[0].y) == [0.05, 0.2, 0.4]
    assert fig.layout.yaxis.title.text == "Share of hidden singles captured"


def test_capture_chart_keeps_missing_values_as_gaps_with_blank_labels():
    # Arrange
    gappy = {"M4": {"capture": {"top_1pct": None, "top_5pct": 0.3, "top_10pct": np.nan}}}

    # Act
    fig = capture_chart(gappy)

    # Assert
    trace = fig.data[0]
    assert list(trace.y) == [None, 0.3, None]
    assert list(trace.text) == ["—", "30%", "—"]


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


def test_shap_bar_puts_largest_first_and_prettifies_names():
    # Arrange
    expected_names = [
        "gust max mph (day-ahead)",
        "precip 7d in (observed)",
        "gust max mph",
        "leaf on",
    ]

    # Act
    fig = shap_bar(RECORDS, title="Drivers")

    # Assert
    trace = fig.data[0]
    assert trace.orientation == "h"
    assert list(trace.y) == expected_names
    assert list(trace.x) == [0.5, 0.3, 0.2, 0.1]
    assert fig.layout.yaxis.autorange == "reversed"
    assert fig.layout.xaxis.title.text == "Mean |SHAP|"
    assert fig.layout.title.text == "Drivers"


def test_shap_bar_keeps_only_top_n_and_ignores_missing_values():
    # Arrange
    records = [*RECORDS, {"feature": "obs_gust40_hrs", "mean_abs_shap": None}]

    # Act
    fig = shap_bar(records, top=2)

    # Assert
    assert list(fig.data[0].x) == [0.5, 0.3]
    assert len(fig.data[0].y) == 2


def test_tail_scatter_sizes_markers_by_sqrt_of_peak_and_draws_identity_line():
    # Arrange
    expected_sizes = [17.0, 28.0, 6.0]

    # Act
    fig = tail_scatter(TAIL)

    # Assert
    identity, points = fig.data
    assert identity.name == "1:1"
    assert identity.line.dash == "dash"
    assert identity.x[1] == pytest.approx(6.0 * 1.05)
    assert points.mode == "markers"
    assert list(points.marker.size) == pytest.approx(expected_sizes)
    assert list(points.text) == ["26001", "26003", "26005"]
    assert "%{text}" in points.hovertemplate
    assert fig.layout.xaxis.title.text == "Actual tail (h)"
    assert fig.layout.yaxis.title.text == "Predicted tail (h)"


def test_tail_scatter_without_peaks_or_fips_uses_base_size_and_no_text():
    # Arrange
    tail = pd.DataFrame(
        {"tail_hours": [1.0, 2.0], "tail_pred": [0.5, 2.5], "peak_customers_out": [0, 0]}
    )

    # Act
    fig = tail_scatter(tail)

    # Assert
    points = fig.data[1]
    assert list(points.marker.size) == [6.0, 6.0]
    assert points.text is None
    assert "%{text}" not in points.hovertemplate


def test_tail_scatter_with_all_zero_tails_uses_unit_axis_limit():
    # Arrange
    tail = pd.DataFrame({"tail_hours": [0.0], "tail_pred": [0.0], "peak_customers_out": [50.0]})

    # Act
    fig = tail_scatter(tail)

    # Assert
    assert fig.data[0].x[1] == pytest.approx(1.05)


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


def test_reliability_chart_names_scenario_and_baseline_curves_in_plain_words():
    # Arrange
    curves = {"A_perfect": BINS, "B_day_ahead": BINS, "climatology": BINS}

    # Act
    fig = reliability_chart(curves)

    # Assert
    assert [t.name for t in fig.data[1:]] == ["Perfect forecast", "Day-ahead", "Climatology"]
    assert fig.data[2].line.color == PALETTE["B_day_ahead"]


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
