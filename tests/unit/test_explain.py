"""Unit tests for outage.models.explain (tiny in-test LightGBM model, offline)."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from outage.features.circuit_features import CONDITION_FEATURES
from outage.models.explain import (
    FEATURE_PHRASES,
    driver_frame,
    drivers_text,
    mean_abs_shap,
    phrase,
    rephrase,
    shap_values,
    top_drivers,
)

pytestmark = pytest.mark.unit

FEATURES = ["w_gust_max_mph", "leaf_on", "obs_precip_3d_in"]


@pytest.fixture(scope="module")
def toy_model() -> tuple[lgb.Booster, pd.DataFrame]:
    """A 20-round binary LightGBM model on 200 synthetic rows with three features."""
    # Arrange
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "w_gust_max_mph": rng.uniform(10, 70, 200),
            "leaf_on": rng.integers(0, 2, 200).astype(float),
            "obs_precip_3d_in": rng.uniform(0, 2, 200),
        }
    )
    signal = 0.05 * X["w_gust_max_mph"] + 1.5 * X["obs_precip_3d_in"] + X["leaf_on"]
    y = (signal + rng.normal(0, 0.5, 200) > signal.median()).astype(int)
    params = {
        "objective": "binary",
        "num_leaves": 7,
        "min_data_in_leaf": 5,
        "verbose": -1,
        "seed": 1,
    }
    # Act
    booster = lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=20)
    return booster, X


class _StubBooster:
    """Stands in for a multiclass booster: its contributions have the wrong width."""

    def feature_name(self) -> list[str]:
        return ["a", "b"]

    def predict(self, data: Any, pred_contrib: bool = False, **kwargs: Any) -> np.ndarray:
        return np.zeros((len(data), 5))


# ----------------------------------------------------------------- SHAP values


def test_shap_values_rows_sum_to_raw_prediction_minus_bias(toy_model):
    # Arrange
    booster, X = toy_model
    # Act
    contrib = shap_values(booster, X)
    full = booster.predict(X, pred_contrib=True)
    raw = booster.predict(X, raw_score=True)
    bias = full[:, -1]
    # Assert
    assert list(contrib.columns) == FEATURES
    assert contrib.shape == (len(X), len(FEATURES))
    np.testing.assert_allclose(contrib.sum(axis=1).to_numpy() + bias, raw, atol=1e-6)


def test_shap_values_follows_booster_column_order(toy_model):
    # Arrange
    booster, X = toy_model
    reordered = X[list(reversed(FEATURES))]
    # Act
    contrib = shap_values(booster, reordered)
    # Assert
    pd.testing.assert_frame_equal(contrib, shap_values(booster, X))


def test_shap_values_rejects_non_single_output_booster():
    # Arrange
    X = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    booster = _StubBooster()
    # Act
    with pytest.raises(ValueError, match="single-output"):
        shap_values(booster, X)
    # Assert
    # (ValueError raised)


def test_mean_abs_shap_sorts_largest_first():
    # Arrange
    contrib = pd.DataFrame({"a": [1.0, -3.0], "b": [0.5, 0.5], "c": [-2.0, 2.0]})
    # Act
    table = mean_abs_shap(contrib)
    # Assert
    assert list(table.columns) == ["feature", "mean_abs_shap"]
    assert table["feature"].tolist() == ["a", "c", "b"]
    np.testing.assert_allclose(table["mean_abs_shap"], [2.0, 2.0, 0.5])


# ----------------------------------------------------------------- phrases


@pytest.mark.parametrize(
    ("feature", "value", "expected"),
    [
        ("gust_max_mph", 52.3, "52 mph gusts"),
        ("fc1_gust_max_mph", 52.3, "52 mph gusts forecast"),
        ("fc2_gust_max_mph", 52.3, "52 mph gusts forecast"),
        ("w_gust_max_mph", 52.3, "52 mph gusts"),
        ("obs_gust_max_mph", 30.0, "30 mph gusts"),
        ("gust40_hrs", 3.2, "3 h of 40+ mph gusts"),
        ("fc1_gust40_hrs", 3.2, "3 h of 40+ mph gusts forecast"),
        ("precip_in", 0.5, "0.50 in of rain"),
        ("fc1_precip_in", 0.5, "0.50 in of rain forecast"),
        ("obs_precip_7d_in", 1.234, "1.2 in of rain in the past week (ground wet)"),
        ("obs_precip_3d_in", 0.5, "0.5 in of rain in the past 3 days"),
        ("thunder_max", 40, "40% thunder chance"),
        ("pzr_max", 25, "25% freezing-rain chance"),
        ("fzra_hrs", 2.4, "2 h of freezing rain"),
        ("tree_canopy_pct", 0.35, "35% tree canopy"),
        ("years_since_trim", 2.34, "2.3 years since trim"),
        ("trim_overdue_yrs", 1.84, "trim 1.8 yrs overdue"),
        ("veg_encroach_est", 0.724, "vegetation regrowth 0.72 (1 = contact)"),
        ("veg_wind_exposure", 31.2, "regrowth x gusts 31"),
        ("pole_age_mean", 52.4, "poles avg 52 yrs"),
        ("pole_age_p90", 71.0, "oldest 10% of poles over 71 yrs"),
        ("share_poles_over_60", 0.31, "31% of poles over 60 yrs"),
        ("transformer_age_mean", 24.6, "transformers avg 25 yrs"),
        ("porcelain_cutout_share", 0.38, "38% porcelain cutouts"),
        ("sic_arrester_share", 0.12, "12% older SiC arresters"),
        ("covered_conductor_share", 0.05, "5% covered conductor"),
        ("replacements_365d", 3, "3 equipment replacements in the past year"),
        ("length_mi", 12.34, "12.3 mi of line"),
        ("pct_overhead", 0.6, "60% overhead"),
        ("outage_days_365d", 4, "4 outage days in the past year"),
        ("singles_30d", 2, "2 singles in the past 30 days"),
        ("singles_365d", 10, "10 singles in the past year"),
        ("m1_prob", 0.37, "county storm risk 37%"),
        ("leaf_on", 1, "leaf-on season"),
        ("w_leaf_on", 1, "leaf-on season"),
    ],
)
def test_phrase_formats_known_features_with_prefix_rules(feature, value, expected):
    # Arrange
    # (feature, value and expected text come from the parametrised cases)
    # Act
    text = phrase(feature, value)
    # Assert
    assert text == expected


def test_phrase_conditional_leaf_on_is_none_when_not_one():
    # Arrange
    value = 0
    # Act
    text = phrase("leaf_on", value)
    # Assert
    assert text is None


@pytest.mark.parametrize(
    ("feature", "value", "expected"),
    [
        ("mystery_feature", 1234.5678, "mystery_feature = 1.23e+03"),
        ("fc1_mystery", 2.0, "fc1_mystery = 2"),
        ("ami_sag_sum_3d", 3, "3 AMI sags/momentaries/incipient signatures in the last 3 days"),
        (
            "ami_momentary_sum_7d",
            7,
            "7 AMI sags/momentaries/incipient signatures in the last 7 days",
        ),
        ("ami_signature_sum", 5, "5 AMI sags/momentaries/incipient signatures"),
    ],
)
def test_phrase_fallbacks_for_unknown_and_ami_features(feature, value, expected):
    # Arrange
    # (feature, value and expected text come from the parametrised cases)
    # Act
    text = phrase(feature, value)
    # Assert
    assert text == expected


@pytest.mark.parametrize("feature", ["gust_max_mph", "mystery_feature", "leaf_on"])
def test_phrase_is_none_for_nan_value(feature):
    # Arrange
    value = float("nan")
    # Act
    text = phrase(feature, value)
    # Assert
    assert text is None


# ----------------------------------------------------------------- drivers


@pytest.fixture
def driver_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Four rows: two positive drivers, none, a single positive, and a positive with no phrase."""
    # Arrange
    names = ["gust_max_mph", "leaf_on", "precip_in"]
    contrib = pd.DataFrame(
        [
            [2.0, -1.0, 0.5],
            [-1.0, -2.0, -0.5],
            [0.1, 0.0, 0.0],
            [0.0, 0.3, 0.0],
        ],
        columns=names,
    )
    X = pd.DataFrame(
        [
            [52.0, 1.0, 0.5],
            [30.0, 0.0, 0.0],
            [45.0, 0.0, 0.0],
            [30.0, 0.0, 0.0],
        ],
        columns=names,
    )
    return contrib, X


def test_top_drivers_uses_only_positive_contributors_and_skips_none(driver_inputs):
    # Arrange
    contrib, X = driver_inputs
    # Act
    drivers = top_drivers(contrib, X, k=3)
    # Assert
    # Row 0: gust (2.0) and precip (0.5) are positive; leaf_on (-1.0) is not reported.
    # Row 1: nothing positive. Row 2: only gust. Row 3: leaf_on is positive but 0, so no phrase.
    assert drivers == [["52 mph gusts", "0.50 in of rain"], [], ["45 mph gusts"], []]


def test_top_drivers_respects_k(driver_inputs):
    # Arrange
    contrib, X = driver_inputs
    # Act
    drivers = top_drivers(contrib, X, k=1)
    # Assert
    assert drivers[0] == ["52 mph gusts"]


def test_drivers_text_joins_phrases_with_comma(driver_inputs):
    # Arrange
    contrib, X = driver_inputs
    # Act
    text = drivers_text(contrib, X, k=3)
    # Assert
    assert text == ["52 mph gusts, 0.50 in of rain", "", "45 mph gusts", ""]


def test_driver_frame_pads_missing_drivers_with_empty_strings(driver_inputs):
    # Arrange
    contrib, X = driver_inputs
    # Act
    table = driver_frame(contrib, X, k=3)
    # Assert
    assert list(table.columns) == ["driver_1", "driver_2", "driver_3"]
    assert table.values.tolist() == [
        ["52 mph gusts", "0.50 in of rain", ""],
        ["", "", ""],
        ["45 mph gusts", "", ""],
        ["", "", ""],
    ]


def test_driver_functions_reject_k_below_one_and_row_mismatch(driver_inputs):
    # Arrange
    contrib, X = driver_inputs
    # Act
    with pytest.raises(ValueError, match="k must be at least 1"):
        top_drivers(contrib, X, k=0)
    with pytest.raises(ValueError, match="rows"):
        top_drivers(contrib, X.iloc[:2], k=3)
    # Assert
    # (both ValueErrors raised)


def test_top_drivers_on_trained_model_contributions(toy_model):
    # Arrange
    booster, X = toy_model
    contrib = shap_values(booster, X)
    # Act
    drivers = top_drivers(contrib, X, k=3)
    table = driver_frame(contrib, X, k=3)
    # Assert
    assert len(drivers) == len(X)
    assert all(len(row) <= 3 for row in drivers)
    assert table.shape == (len(X), 3)


@pytest.mark.parametrize(
    ("feature", "value", "expected"),
    [
        ("sag_count_slope_7d", 0.4, "AMI sags rising over the past week"),
        ("ami_stuck_7d", 3, "3 days of stuck AMI readings"),
        ("last_gasp_restore_pairs_3d", 2, "2 meter last-gasp/restore pairs in the last 3 days"),
        ("rural", 0, None),
        ("rural", 1, "rural circuit"),
    ],
)
def test_circuit_and_ami_features_have_plain_phrases(feature, value, expected) -> None:
    # Arrange
    name, v = feature, value
    # Act
    text = phrase(name, v)
    # Assert
    assert text == expected


def test_phrase_trim_overdue_is_none_when_not_overdue() -> None:
    # Arrange
    values = [0.0, -0.5]
    # Act
    texts = [phrase("trim_overdue_yrs", v) for v in values]
    # Assert
    assert texts == [None, None]


def test_phrase_table_covers_every_condition_feature_and_drops_removed_one() -> None:
    # Arrange
    names = CONDITION_FEATURES
    # Act
    missing = [name for name in names if name not in FEATURE_PHRASES]
    # Assert
    assert missing == []
    assert "pole_age_yrs" not in FEATURE_PHRASES


def test_rephrase_turns_stored_fallbacks_into_phrases() -> None:
    # Arrange
    stored = [
        "customers = 3.42e+03",
        "fc1_wind_max_mph = 17",
        "leaf_on = 0",
        "52 mph gusts forecast",
        "unknown_x = 4",
        "fc1_ice_in = n/a",
        "trim_overdue_yrs = 2.46",
        "trim_overdue_yrs = 0",
    ]
    # Act
    out = [rephrase(text) for text in stored]
    # Assert
    assert out == [
        "3,420 customers in the county",
        "17 mph sustained wind forecast",
        "",
        "52 mph gusts forecast",
        "unknown_x = 4",
        "fc1_ice_in = n/a",
        "trim 2.5 yrs overdue",
        "",
    ]


def test_top_drivers_report_a_repeated_phrase_once() -> None:
    # Arrange: doy_sin and doy_cos both read "time of year"
    contrib = pd.DataFrame({"doy_sin": [0.5], "doy_cos": [0.4], "w_gust_max_mph": [0.3]})
    X = pd.DataFrame({"doy_sin": [0.2], "doy_cos": [0.9], "w_gust_max_mph": [41.0]})
    # Act
    drivers = top_drivers(contrib, X, k=3)
    # Assert
    assert drivers == [["time of year", "41 mph gusts"]]
