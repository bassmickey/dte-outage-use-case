"""Offline unit tests for the pure helpers behind the Streamlit page views (small frames only)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from outage.ui.views import ami, common, home, performance, planner, statewide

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


def test_risk_dates_and_default_date_pick_the_highest_total_risk():
    # Arrange
    risk = _risk_frame()

    # Act
    dates = planner.risk_dates(risk)
    default = planner.default_date(risk)

    # Assert
    assert dates == [dt.date(2024, 7, 1), dt.date(2024, 7, 2)]
    assert default == dt.date(2024, 7, 2)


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


def test_risk_summary_scores_only_circuits_with_a_risk_value():
    # Arrange
    frame = pd.DataFrame({"risk": [0.5, np.nan, 0.25], "n_singles": [2, 1, np.nan]})

    # Act
    summary = planner.risk_summary(frame)

    # Assert
    assert summary["circuits"] == 3
    assert summary["scored"] == 2
    assert summary["mean_risk"] == pytest.approx(0.375)
    assert summary["expected_singles"] == pytest.approx(0.75)
    assert summary["actual_singles"] == 3
    assert summary["actual_circuits"] == 2


def test_risk_summary_has_no_mean_without_scores():
    # Arrange
    frame = pd.DataFrame({"risk": [np.nan], "n_singles": [np.nan]})

    # Act
    summary = planner.risk_summary(frame)

    # Assert
    assert summary["mean_risk"] is None
    assert summary["actual_singles"] == 0


def test_summary_cards_format_each_headline_value():
    # Arrange
    summary = {
        "circuits": 20,
        "scored": 18,
        "mean_risk": 0.5234,
        "expected_singles": 10.25,
        "actual_singles": 65,
        "actual_circuits": 40,
    }

    # Act
    cards = planner.summary_cards(summary, planner.MODEL_M5, dt.date(2024, 7, 15))

    # Assert
    assert cards[0] == ("Circuits shown", "20", "18 with a risk score")
    assert cards[1] == ("Mean circuit risk", "52.3%", planner.MODEL_M5)
    assert cards[2] == ("Expected circuits with a single", "10.3", "sum of circuit risk")
    assert cards[3] == ("Actual circuits with a single", "40", "65 singles on Jul 15, 2024")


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


def test_sweep_table_formats_names_percentages_and_drivers():
    # Arrange
    sweep = pd.DataFrame(
        {
            "rank": [1, 2],
            "circuit_id": ["C001", "C002"],
            "county_fips": ["26163", "99999"],
            "risk": [0.8, 0.25],
            "distance_mi": [0.0, 3.26],
            "driver_1": ["fc1_gust_max_mph", None],
            "driver_2": ["", None],
            "driver_3": [None, None],
            "expected_singles": [0.8, 0.25],
        }
    )

    # Act
    table = planner.sweep_table(sweep, {"26163": "Wayne"})

    # Assert
    assert list(table["County"]) == ["Wayne", "99999"]
    assert list(table["Risk"]) == ["80%", "25%"]
    assert list(table["Miles to a work area"]) == ["0.0", "3.3"]
    assert list(table["Drivers"]) == ["gust max mph (day-ahead)", ""]


def test_sweep_table_is_empty_with_its_columns_for_no_circuits():
    # Arrange
    sweep = pd.DataFrame(columns=["rank"])

    # Act
    table = planner.sweep_table(sweep, {})

    # Assert
    assert table.empty
    assert list(table.columns) == list(planner.SWEEP_COLUMNS)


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


# ---------------------------------------------------------------------------
# performance
# ---------------------------------------------------------------------------


def test_block_returns_a_dict_only_for_mappings():
    # Arrange
    source = {"good": {"pr_auc": 0.5}, "bad": [1, 2]}

    # Act
    good = performance._block(source, "good")
    bad = performance._block(source, "bad")
    absent = performance._block(None, "good")

    # Assert
    assert good == {"pr_auc": 0.5}
    assert bad == {}
    assert absent == {}


def test_tuning_table_skips_missing_scenarios():
    # Arrange
    m1 = {
        "B_day_ahead": {"pr_auc": 0.62, "tuned_pr_auc": 0.63, "default_pr_auc": 0.6, "brier": 0.059}
    }

    # Act
    table = performance.tuning_table(m1)

    # Assert
    assert list(table["Scenario"]) == ["Day-ahead"]
    assert table.iloc[0]["Tuned PR-AUC"] == "0.630"


def test_m2_table_reads_targets_scenarios_and_any_deviance_family():
    # Arrange
    m2 = {
        "customer_hours": {
            "B_day_ahead": {"mae": 2460.7, "tweedie_deviance": 138.8, "default": {"mae": 2348.9}},
            "climatology": {"mae": 3902.3, "tweedie_deviance": 241.5},
            "D_mismatch": {"mae": 1.0},  # not an M2 scenario
        },
        "singles_proxy": {"A_perfect": {"mae": 2.17, "poisson_deviance": 2.39}},
    }

    # Act
    table = performance.m2_table(m2)

    # Assert
    assert list(table.columns) == list(performance.M2_COLUMNS)
    assert table[["Target", "Scenario"]].values.tolist() == [
        ["Customer-hours", "Day-ahead"],
        ["Customer-hours", "Climatology"],
        ["Singles proxy", "Perfect forecast"],
    ]
    assert table.iloc[0][["MAE", "Default MAE", "Deviance"]].tolist() == [
        "2,460.70",
        "2,348.90",
        "138.80",
    ]
    assert table.iloc[1]["Default MAE"] == "—"
    assert table.iloc[2]["Deviance"] == "2.39"


def test_m2_table_is_none_without_any_mae():
    # Arrange
    no_mae = {"customer_hours": {"B_day_ahead": {"rmse": 3.0}}}

    # Act
    none = performance.m2_table(no_mae)
    empty = performance.m2_table(None)

    # Assert
    assert none is None
    assert empty is None


def test_reliability_curves_keep_only_the_curves_that_exist():
    # Arrange
    bins = [{"mean_pred": 0.1, "obs_rate": 0.1, "count": 5}]
    m1 = {
        "A_perfect": {"reliability_bins": bins},
        "baselines": {"climatology": {"reliability_bins": bins}},
    }

    # Act
    curves = performance.reliability_curves(m1)

    # Assert
    assert list(curves) == ["A_perfect", "climatology"]


def test_reliability_curves_are_empty_without_metrics():
    # Arrange
    m1 = None

    # Act
    curves = performance.reliability_curves(m1)

    # Assert
    assert curves == {}


def test_mae_table_lists_the_four_models():
    # Arrange
    tail = {
        "tuned": {"mae": 1.9},
        "default": {"mae": 2.3},
        "baselines": {"county_median": {"mae": 2.8}, "overall_median": {"mae": 3.1}},
    }

    # Act
    table = performance.mae_table(tail)

    # Assert
    assert list(table["MAE"]) == ["1.9 h", "2.3 h", "2.8 h", "3.1 h"]


def test_circuit_table_lists_present_models_only():
    # Arrange
    circuit = {
        "M4": {
            "pr_auc": 0.42,
            "brier": 0.018,
            "capture": {"top_5pct": 0.55},
            "capture_hidden": {"top_5pct": 0.45},
        }
    }

    # Act
    table = performance.circuit_table(circuit)

    # Assert
    assert list(table["Model"]) == [performance.CIRCUIT_MODELS["M4"]]
    assert table.iloc[0]["Top 5% capture"] == "55%"


def test_circuit_table_is_empty_without_circuit_metrics():
    # Arrange
    circuit: dict = {}

    # Act
    table = performance.circuit_table(circuit)

    # Assert
    assert table.empty
    assert list(table.columns) == list(performance.CIRCUIT_COLUMNS)


def test_uplift_text_formats_signed_gains_and_handles_missing():
    # Arrange
    uplift = {"pr_auc_delta": 0.04, "capture_top_5pct_delta": 0.06}

    # Act
    text = performance.uplift_text(uplift)
    none = performance.uplift_text(None)
    missing_value = performance.uplift_text({"pr_auc_delta": None})

    # Assert
    assert text == "Illustrative AMI gain: PR-AUC +0.04, top 5% capture +6 points."
    assert none is None
    assert "PR-AUC —" in missing_value


# ---------------------------------------------------------------------------
# home
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("years", "expected"),
    [
        ([2018, 2025], "2018–2025"),
        ([2024, 2024], "2024"),
        (None, "—"),
        ([], "—"),
    ],
)
def test_period_label_spans_the_years(years, expected):
    # Arrange
    value = years

    # Act
    label = home.period_label(value)

    # Assert
    assert label == expected


def test_county_count_prefers_the_summary_then_the_table_rows():
    # Arrange
    with_summary = {"counties": 83}
    without = {}

    # Act
    from_summary = home.county_count(with_summary, 3)
    from_rows = home.county_count(without, 3)

    # Assert
    assert from_summary == 83
    assert from_rows == 3


def test_real_vs_synthetic_table_has_both_layers():
    # Arrange
    layers = ("Real", "Synthetic")

    # Act
    table = home.real_vs_synthetic_table()

    # Assert
    assert table.startswith("| Layer | Data | Used for |")
    assert all(f"| {layer} |" in table for layer in layers)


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


def test_default_date_prefers_the_best_focused_sweep_day():
    # Arrange: 07-01 catches most but sweeps too many circuits; 07-02 is the best focused day
    risk = _risk_frame()
    sweep = pd.DataFrame(
        {
            "model": ["M5", "M5", "M5", "M4"],
            "date": pd.to_datetime(["2024-07-01", "2024-07-02", "2024-07-03", "2024-07-03"]),
            "n_swept": [500, 40, 30, 10],
            "captured": [90, 25, 10, 99],
        }
    )
    # Act
    focused = planner.default_date(risk, sweep, max_swept=100)
    none_fit = planner.default_date(risk, sweep, max_swept=5)
    no_sweep = planner.default_date(risk, sweep.iloc[0:0], max_swept=100)
    # Assert
    assert focused == dt.date(2024, 7, 2)
    assert none_fit == planner.default_date(risk)  # falls back to the highest total risk
    assert no_sweep == planner.default_date(risk)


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
