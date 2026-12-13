"""Unit tests for outage.models.evaluate, on tiny hand-computed toy data."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from outage.models.evaluate import (
    capture_at_top_k,
    classification_metrics,
    climatology_baseline,
    persistence_baseline,
    regression_metrics,
    reliability_bins,
    skill_retained,
    summarize_binary,
    to_jsonable,
)

pytestmark = pytest.mark.unit


# ----------------------------------------------------------------- classification


def test_classification_metrics_matches_hand_computed_values():
    # Arrange
    # Scores sorted descending: 0.8 (pos), 0.4 (neg), 0.35 (pos), 0.1 (neg).
    # ROC: 3 of 4 (pos, neg) pairs ordered correctly -> 0.75.
    # Average precision: 0.5*1 + 0.5*(2/3) = 5/6.
    # Brier: (0.1^2 + 0.4^2 + 0.65^2 + 0.2^2) / 4 = 0.158125.
    y = [0, 0, 1, 1]
    p = [0.1, 0.4, 0.35, 0.8]
    # Act
    metrics = classification_metrics(y, p)
    # Assert
    assert metrics["pr_auc"] == pytest.approx(5 / 6)
    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["brier"] == pytest.approx(0.158125)
    assert metrics["base_rate"] == pytest.approx(0.5)
    assert metrics["n"] == 4
    assert metrics["n_pos"] == 2


def test_classification_metrics_no_positives_gives_nan_for_auc():
    # Arrange
    y = [0, 0, 0]
    p = [0.1, 0.2, 0.3]
    # Act
    metrics = classification_metrics(y, p)
    # Assert
    assert math.isnan(metrics["pr_auc"])
    assert math.isnan(metrics["roc_auc"])
    assert metrics["base_rate"] == 0.0
    assert metrics["n_pos"] == 0
    assert metrics["brier"] == pytest.approx((0.01 + 0.04 + 0.09) / 3)


def test_classification_metrics_all_positives_gives_nan_roc_but_perfect_pr():
    # Arrange
    y = [1, 1]
    p = [0.2, 0.9]
    # Act
    metrics = classification_metrics(y, p)
    # Assert
    assert math.isnan(metrics["roc_auc"])
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["base_rate"] == 1.0


def test_classification_metrics_empty_input_gives_nan_rates_and_zero_counts():
    # Arrange
    y: list[int] = []
    p: list[float] = []
    # Act
    metrics = classification_metrics(y, p)
    # Assert
    assert math.isnan(metrics["pr_auc"])
    assert math.isnan(metrics["roc_auc"])
    assert math.isnan(metrics["brier"])
    assert math.isnan(metrics["base_rate"])
    assert metrics["n"] == 0
    assert metrics["n_pos"] == 0


@pytest.mark.parametrize(
    ("y", "p", "message"),
    [
        ([0, 1], [0.5], "same length"),
        ([0, 2], [0.5, 0.5], "only 0 and 1"),
        ([0, 1], [0.5, 1.5], "probabilities"),
    ],
)
def test_classification_metrics_rejects_bad_inputs(y, p, message):
    # Arrange
    # (parametrised inputs above)
    # Act
    with pytest.raises(ValueError, match=message):
        classification_metrics(y, p)
    # Assert
    # (ValueError raised with the expected message)


# ----------------------------------------------------------------- reliability


def test_reliability_bins_equal_width_and_omits_empty_bins():
    # Arrange
    y = [0, 1, 1, 0]
    p = [0.05, 0.15, 0.95, 0.95]
    # Act
    bins = reliability_bins(y, p, n_bins=10)
    # Assert
    assert [b["count"] for b in bins] == [1, 1, 2]
    assert bins[0] == {
        "bin_lower": 0.0,
        "bin_upper": 0.1,
        "mean_pred": pytest.approx(0.05),
        "obs_rate": 0.0,
        "count": 1,
    }
    assert bins[2]["bin_lower"] == pytest.approx(0.9)
    assert bins[2]["bin_upper"] == pytest.approx(1.0)
    assert bins[2]["mean_pred"] == pytest.approx(0.95)
    assert bins[2]["obs_rate"] == pytest.approx(0.5)


def test_reliability_bins_puts_probability_one_in_last_bin():
    # Arrange
    y = [0, 1, 1]
    p = [0.0, 0.5, 1.0]
    # Act
    bins = reliability_bins(y, p, n_bins=2)
    # Assert
    assert len(bins) == 2
    assert bins[0]["count"] == 1
    assert bins[1]["count"] == 2
    assert bins[1]["mean_pred"] == pytest.approx(0.75)
    assert bins[1]["obs_rate"] == pytest.approx(1.0)


def test_reliability_bins_empty_input_returns_empty_list():
    # Arrange
    y: list[int] = []
    p: list[float] = []
    # Act
    bins = reliability_bins(y, p)
    # Assert
    assert bins == []


def test_reliability_bins_rejects_zero_bins():
    # Arrange
    y = [0, 1]
    p = [0.2, 0.8]
    # Act
    with pytest.raises(ValueError, match="n_bins"):
        reliability_bins(y, p, n_bins=0)
    # Assert
    # (ValueError raised)


# ----------------------------------------------------------------- regression


def test_regression_poisson_metrics_match_hand_computed_values():
    # Arrange
    # Deviance of y=0 at mu=1 is 2; y=2 at mu=2 is 0; mean = 1.
    # MAE = (1 + 0) / 2 = 0.5; RMSE = sqrt(1 / 2).
    y = [0, 2]
    pred = [1.0, 2.0]
    # Act
    metrics = regression_metrics(y, pred, kind="poisson")
    # Assert
    assert metrics["poisson_deviance"] == pytest.approx(1.0)
    assert metrics["mae"] == pytest.approx(0.5)
    assert metrics["rmse"] == pytest.approx(math.sqrt(0.5))
    assert metrics["n"] == 2
    assert "tweedie_deviance" not in metrics


def test_regression_tweedie_deviance_matches_hand_computed_value():
    # Arrange
    # Tweedie power 1.5: y=0 at mu=1 gives 2 * 1 / 0.5 = 4; y=2 at mu=2 gives 0; mean = 2.
    y = [0, 2]
    pred = [1.0, 2.0]
    # Act
    metrics = regression_metrics(y, pred, kind="tweedie", tweedie_power=1.5)
    # Assert
    assert metrics["tweedie_deviance"] == pytest.approx(2.0)
    assert "poisson_deviance" not in metrics


def test_regression_clips_zero_predictions_before_deviance():
    # Arrange
    # A zero prediction would make the deviance undefined; it is clipped to 1e-9, so the
    # deviance of y=0 is 2 * 1e-9.
    y = [0.0]
    pred = [0.0]
    # Act
    metrics = regression_metrics(y, pred, kind="poisson")
    # Assert
    assert metrics["poisson_deviance"] == pytest.approx(2e-9)


def test_regression_mae_kind_has_no_deviance_key():
    # Arrange
    y = [1.0, 3.0]
    pred = [2.0, 2.0]
    # Act
    metrics = regression_metrics(y, pred, kind="mae")
    # Assert
    assert metrics["mae"] == pytest.approx(1.0)
    assert metrics["rmse"] == pytest.approx(1.0)
    assert not any(key.endswith("_deviance") for key in metrics)


def test_regression_empty_input_gives_nan_and_zero_count():
    # Arrange
    y: list[float] = []
    pred: list[float] = []
    # Act
    metrics = regression_metrics(y, pred, kind="poisson")
    # Assert
    assert math.isnan(metrics["mae"])
    assert math.isnan(metrics["rmse"])
    assert math.isnan(metrics["poisson_deviance"])
    assert metrics["n"] == 0


def test_regression_r2_perfect_fit_is_one_on_both_scales():
    # Arrange
    y = [0.0, 2.0, 5.0]
    pred = [0.0, 2.0, 5.0]
    # Act
    metrics = regression_metrics(y, pred, kind="mae")
    # Assert
    assert metrics["r2"] == pytest.approx(1.0)
    assert metrics["r2_log1p"] == pytest.approx(1.0)


def test_regression_r2_of_mean_prediction_is_zero():
    # Arrange
    # Predicting the mean everywhere leaves SS_res equal to SS_tot, so R² is 0.
    y = [1.0, 2.0, 3.0, 4.0]
    pred = [2.5, 2.5, 2.5, 2.5]
    # Act
    metrics = regression_metrics(y, pred, kind="mae")
    # Assert
    assert metrics["r2"] == pytest.approx(0.0)


def test_regression_r2_worse_than_mean_is_negative():
    # Arrange
    # SS_tot = 1 + 0 + 1 = 2; SS_res = 4 + 0 + 4 = 8; R² = 1 - 8 / 2 = -3.
    y = [1.0, 2.0, 3.0]
    pred = [3.0, 2.0, 1.0]
    # Act
    metrics = regression_metrics(y, pred, kind="mae")
    # Assert
    assert metrics["r2"] == pytest.approx(-3.0)
    assert metrics["r2_log1p"] < 0


def test_regression_r2_is_nan_when_y_is_constant():
    # Arrange
    y = [2.0, 2.0, 2.0]
    pred = [1.0, 2.0, 3.0]
    # Act
    metrics = regression_metrics(y, pred, kind="poisson")
    # Assert
    assert math.isnan(metrics["r2"])
    assert math.isnan(metrics["r2_log1p"])


def test_regression_r2_is_nan_for_empty_and_single_pair():
    # Arrange
    empty: list[float] = []
    single_y = [4.0]
    single_p = [3.0]
    # Act
    from_empty = regression_metrics(empty, empty, kind="poisson")
    from_single = regression_metrics(single_y, single_p, kind="poisson")
    # Assert
    assert math.isnan(from_empty["r2"]) and math.isnan(from_empty["r2_log1p"])
    assert math.isnan(from_single["r2"]) and math.isnan(from_single["r2_log1p"])


def test_regression_r2_drops_nan_pairs_but_mae_keeps_them():
    # Arrange
    # The last pair has a NaN outcome. Without it, y=[1,2,3] and p=[3,2,1] give R² = -3.
    # The existing MAE keeps propagating NaN, as it did before R² was added.
    y = [1.0, 2.0, 3.0, np.nan]
    pred = [3.0, 2.0, 1.0, 5.0]
    # Act
    metrics = regression_metrics(y, pred, kind="mae")
    # Assert
    assert metrics["r2"] == pytest.approx(-3.0)
    assert math.isnan(metrics["mae"])


def test_regression_r2_drops_nan_predictions():
    # Arrange
    # The NaN prediction pairs with y=2, so the remaining pairs are y=[1,3] and p=[3,1].
    # SS_tot = 2; SS_res = 4 + 4 = 8; R² = -3.
    y = [1.0, 2.0, 3.0]
    pred = [3.0, np.nan, 1.0]
    # Act
    metrics = regression_metrics(y, pred, kind="mae")
    # Assert
    assert metrics["r2"] == pytest.approx(-3.0)


def test_regression_r2_log1p_clips_negative_predictions_at_zero():
    # Arrange
    # The -5 prediction is clipped to 0 on the log scale, so log1p(p) equals log1p(y) exactly.
    # Raw: SS_tot = 2 (y = 0, 1, 2 around mean 1); SS_res = 25 + 0 + 0; R² = 1 - 25 / 2.
    y = [0.0, 1.0, 2.0]
    pred = [-5.0, 1.0, 2.0]
    # Act
    metrics = regression_metrics(y, pred, kind="mae")
    # Assert
    assert metrics["r2_log1p"] == pytest.approx(1.0)
    assert metrics["r2"] == pytest.approx(1 - 25 / 2)


def test_regression_r2_log1p_differs_from_raw_for_heavy_tailed_outcomes():
    # Arrange
    # Four small outages and one large one. The large one is missed by 50 customer-hours.
    # Raw: SS_tot = 21² + 20² + 19² + 18² + 78² = 7610 (mean 22); SS_res = 50² = 2500.
    # Raw R² = 1 - 2500 / 7610 ≈ 0.6715. On the log1p scale the same miss is small, ≈ 0.9524.
    y = [1.0, 2.0, 3.0, 4.0, 100.0]
    pred = [1.0, 2.0, 3.0, 4.0, 50.0]
    # Act
    metrics = regression_metrics(y, pred, kind="poisson")
    # Assert
    assert metrics["r2"] == pytest.approx(1 - 2500 / 7610)
    assert metrics["r2_log1p"] == pytest.approx(0.95244, abs=1e-4)
    assert metrics["r2_log1p"] > metrics["r2"] + 0.2


def test_regression_rejects_unknown_kind_and_length_mismatch():
    # Arrange
    y = [1.0, 2.0]
    pred = [1.0]
    # Act
    with pytest.raises(ValueError, match="unknown kind"):
        regression_metrics(y, [1.0, 2.0], kind="gaussian")
    with pytest.raises(ValueError, match="same length"):
        regression_metrics(y, pred)
    # Assert
    # (both ValueErrors raised)


# ----------------------------------------------------------------- baselines


def test_climatology_baseline_uses_group_mean_then_overall_mean():
    # Arrange
    # County A in month 1 averages (1 + 3) / 2 = 2; county B in month 1 is 5.
    # Overall training mean is (1 + 3 + 5) / 3 = 3, used for unseen groups.
    train = pd.DataFrame({"county_fips": ["A", "A", "B"], "month": [1, 1, 1], "y": [1.0, 3.0, 5.0]})
    test = pd.DataFrame({"county_fips": ["A", "B", "C", "A"], "month": [1, 1, 1, 2]})
    # Act
    preds = climatology_baseline(train, test, keys=["county_fips", "month"], target="y")
    # Assert
    np.testing.assert_allclose(preds, [2.0, 5.0, 3.0, 3.0])


def test_persistence_baseline_lags_within_group_and_fills_missing_with_zero():
    # Arrange
    df = pd.DataFrame(
        {
            "county_fips": ["A", "A", "A", "B"],
            "date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-02"],
            "y": [1.0, 4.0, 9.0, 7.0],
        }
    )
    # Act
    lag1 = persistence_baseline(df, "y", "county_fips", lag_days=1)
    lag2 = persistence_baseline(df, "y", "county_fips", lag_days=2)
    # Assert
    # lag 1: A-Jan1 has no Dec31 (0); A-Jan2 gets 1; A-Jan3 gets 4; B-Jan2 has no B-Jan1 (0).
    np.testing.assert_allclose(lag1, [0.0, 1.0, 4.0, 0.0])
    # lag 2: A-Jan3 gets A-Jan1 = 1; the others have no matching day.
    np.testing.assert_allclose(lag2, [0.0, 0.0, 1.0, 0.0])


def test_persistence_baseline_rejects_duplicate_unit_days():
    # Arrange
    df = pd.DataFrame(
        {"county_fips": ["A", "A"], "date": ["2024-01-01", "2024-01-01"], "y": [1.0, 2.0]}
    )
    # Act
    with pytest.raises(ValueError, match="one row per unit and day"):
        persistence_baseline(df, "y", "county_fips")
    # Assert
    # (ValueError raised)


# ----------------------------------------------------------------- skill and capture


def test_skill_retained_is_ratio_of_gains_over_baseline():
    # Arrange
    # (0.65 - 0.5) / (0.8 - 0.5) = 0.5
    score_b, score_a, base = 0.65, 0.8, 0.5
    # Act
    retained = skill_retained(score_b, score_a, base)
    # Assert
    assert retained == pytest.approx(0.5)


def test_skill_retained_direction_flag_gives_same_ratio():
    # Arrange
    # Lower-is-better convention: (base - B) / (base - A) is the same ratio.
    score_b, score_a, base = 0.65, 0.8, 0.5
    # Act
    retained = skill_retained(score_b, score_a, base, higher_is_better=False)
    # Assert
    assert retained == pytest.approx(0.5)


def test_skill_retained_is_nan_when_perfect_equals_baseline():
    # Arrange
    score_b, score_a, base = 0.4, 0.5, 0.5
    # Act
    retained = skill_retained(score_b, score_a, base)
    # Assert
    assert math.isnan(retained)


def test_capture_at_top_k_on_two_day_toy_example():
    # Arrange
    # Day 1 (scores, targets): (0.9, 1) (0.8, 0) (0.7, 1) (0.1, 0). Total target 2.
    #   top 25% (1 unit): hits 1; top 50% (2 units): hits 1; top 75% (3 units): hits 2.
    # Day 2: (0.3, 1) (0.6, 0) (0.2, 0) (0.4, 1). Total target 2.
    #   top 25% (1 unit, score 0.6): hits 0; top 50% (0.6, 0.4): hits 1;
    #   top 75% (0.6, 0.4, 0.3): hits 2.
    # Overall: 1/4, 2/4 and 4/4.
    df = pd.DataFrame(
        {
            "date": ["d1"] * 4 + ["d2"] * 4,
            "score": [0.9, 0.8, 0.7, 0.1, 0.3, 0.6, 0.2, 0.4],
            "y": [1, 0, 1, 0, 1, 0, 0, 1],
        }
    )
    # Act
    capture = capture_at_top_k(df, "score", "y", ks=(0.25, 0.5, 0.75))
    # Assert
    assert capture == {
        "top_25pct": pytest.approx(0.25),
        "top_50pct": pytest.approx(0.5),
        "top_75pct": pytest.approx(1.0),
    }


def test_capture_at_top_k_uses_ceiling_and_ignores_float_noise():
    # Arrange
    # 100 units on one day: the top 8 all have target 1, so the total is 8.
    # k = 0.07 selects ceil(7) = 7 units (0.07 * 100 is 7.000000000000001 in floats).
    # Capture = 7 / 8.
    n = 100
    df = pd.DataFrame(
        {
            "date": ["d1"] * n,
            "score": np.arange(n, 0, -1, dtype=float),
            "y": [1] * 8 + [0] * (n - 8),
        }
    )
    # Act
    capture = capture_at_top_k(df, "score", "y", ks=(0.07,))
    # Assert
    assert capture["top_7pct"] == pytest.approx(7 / 8)


def test_capture_at_top_k_default_keys_and_nan_without_targets():
    # Arrange
    df = pd.DataFrame(
        {"date": ["d1"] * 5, "score": [5.0, 4.0, 3.0, 2.0, 1.0], "y": [0, 0, 0, 0, 0]}
    )
    # Act
    capture = capture_at_top_k(df, "score", "y")
    # Assert
    assert list(capture) == ["top_1pct", "top_5pct", "top_10pct"]
    assert all(math.isnan(v) for v in capture.values())


def test_capture_at_top_k_rejects_k_outside_unit_interval():
    # Arrange
    df = pd.DataFrame({"date": ["d1"], "score": [1.0], "y": [1]})
    # Act
    with pytest.raises(ValueError, match="k must be in"):
        capture_at_top_k(df, "score", "y", ks=(0.0,))
    # Assert
    # (ValueError raised)


# ----------------------------------------------------------------- summaries and JSON


def test_summarize_binary_merges_extra_and_is_json_serialisable():
    # Arrange
    y = [0, 0, 1, 1]
    p = [0.1, 0.4, 0.35, 0.8]
    # Act
    summary = summarize_binary(y, p, extra={"model": "county_m1"})
    text = json.dumps(summary)
    # Assert
    assert summary["model"] == "county_m1"
    assert summary["n"] == 4
    assert summary["reliability_bins"][0]["count"] == 1
    assert json.loads(text)["roc_auc"] == pytest.approx(0.75)


def test_summarize_binary_turns_undefined_roc_into_null():
    # Arrange
    y = [0, 0]
    p = [0.1, 0.2]
    # Act
    summary = summarize_binary(y, p)
    text = json.dumps(summary)
    # Assert
    assert summary["roc_auc"] is None
    assert json.loads(text)["roc_auc"] is None


def test_to_jsonable_converts_numpy_pandas_and_non_finite_values():
    # Arrange
    obj = {
        "nan": np.float64("nan"),
        "int": np.int64(3),
        "float": np.float32(0.5),
        "arr": np.array([1.0, np.inf]),
        "bools": (np.bool_(True), False),
        "series": pd.Series([1.5, np.nan]),
        "stamp": pd.Timestamp("2024-01-02"),
        "missing": pd.NA,
        "nested": {1: [np.int32(2)]},
        "text": "kept",
    }
    # Act
    result = to_jsonable(obj)
    text = json.dumps(result)
    # Assert
    assert result["nan"] is None
    assert result["int"] == 3 and type(result["int"]) is int
    assert result["float"] == 0.5 and type(result["float"]) is float
    assert result["arr"] == [1.0, None]
    assert result["bools"] == [True, False]
    assert result["series"] == [1.5, None]
    assert result["stamp"] == "2024-01-02T00:00:00"
    assert result["missing"] is None
    assert result["nested"] == {"1": [2]}
    assert result["text"] == "kept"
    assert "NaN" not in text and "Infinity" not in text


def test_to_jsonable_leaves_unknown_objects_unchanged():
    # Arrange
    marker = object()
    # Act
    result = to_jsonable(marker)
    # Assert
    assert result is marker


def test_to_jsonable_turns_dataframe_into_list_of_records():
    # Arrange
    frame = pd.DataFrame({"county_fips": ["26001"], "p": [np.float64(0.25)]})
    # Act
    result = to_jsonable(frame)
    # Assert
    assert result == [{"county_fips": "26001", "p": 0.25}]
