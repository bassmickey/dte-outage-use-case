"""Unit tests for the county model helpers (M1/M2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from outage.config import Config
from outage.contracts import write_table
from outage.features import county_features as cf
from outage.models import county_model as cm

pytestmark = pytest.mark.unit


def _write(cfg: Config, df: pd.DataFrame) -> None:
    write_table(df, cfg.processed / cf.OUT_FEATURES, "county_day")


def test_load_features_keeps_rows_with_all_weather_versions(cfg, county_features_df) -> None:
    # Arrange
    _write(cfg, county_features_df)
    # Act
    df = cm.load_features(cfg)
    # Assert
    assert len(df) == len(county_features_df) - 1
    assert {"year", "month"} <= set(df.columns)


def test_load_features_missing_file_raises(cfg) -> None:
    # Arrange
    path = cfg.processed / cf.OUT_FEATURES
    # Act / Assert
    assert not path.exists()
    with pytest.raises(FileNotFoundError, match="train-county"):
        cm.load_features(cfg)


def test_split_rows_drops_low_coverage_years_and_keeps_test_years(cfg, county_features_df) -> None:
    # Arrange
    _write(cfg, county_features_df)
    df = cm.load_features(cfg)
    # Act
    train, test, excluded = cm.split_rows(df, cfg)
    # Assert
    assert excluded == [2019]
    assert sorted(train["year"].unique()) == [2020, 2021, 2022, 2023]
    assert sorted(test["year"].unique()) == [2024, 2025]


@pytest.mark.parametrize(
    ("scenario", "side", "first"),
    [
        ("A_perfect", "train", "obs_gust_max_mph"),
        ("B_day_ahead", "test", "fc1_gust_max_mph"),
        ("C_two_day", "train", "fc2_gust_max_mph"),
        ("D_mismatch", "train", "w_gust_max_mph"),
        ("D_mismatch", "test", "w_gust_max_mph"),
    ],
)
def test_scenario_matrix_picks_weather_version(county_features_df, scenario, side, first) -> None:
    # Arrange
    df = county_features_df
    # Act
    X = cm.scenario_matrix(df, scenario, side)
    # Assert
    assert X.columns[0] == first
    assert "health" not in X.columns and "y_outage_day" not in X.columns


def test_scenario_d_test_side_carries_forecast_values(county_features_df) -> None:
    # Arrange
    df = county_features_df
    # Act
    X_train = cm.scenario_matrix(df, "D_mismatch", "train")
    X_test = cm.scenario_matrix(df, "D_mismatch", "test")
    # Assert
    assert list(X_train.columns) == list(X_test.columns)
    assert np.allclose(X_train["w_gust_max_mph"], df["obs_gust_max_mph"])
    assert np.allclose(X_test["w_gust_max_mph"], df["fc1_gust_max_mph"])


def test_skill_block_uses_climatology_baseline() -> None:
    # Arrange
    m1 = {
        "A_perfect": {"pr_auc": 0.6, "brier": 0.05},
        "B_day_ahead": {"pr_auc": 0.4, "brier": 0.07},
        "C_two_day": {"pr_auc": 0.3, "brier": 0.08},
        "baselines": {"climatology": {"pr_auc": 0.2, "brier": 0.09}},
    }
    # Act
    skill = cm.skill_block(m1)
    # Assert
    assert skill["pr_auc"] == pytest.approx(0.5)
    assert skill["two_day_pr_auc"] == pytest.approx(0.25)
    assert skill["brier"] == pytest.approx(0.5)


def test_baselines_returns_climatology_and_persistence(county_features_df) -> None:
    # Arrange
    df = county_features_df.assign(month=county_features_df["date"].dt.month)
    train = df[df["date"].dt.year <= 2023]
    test = df[df["date"].dt.year >= 2024].reset_index(drop=True)
    # Act
    out = cm.baselines(train, test, "y_outage_day")
    # Assert
    assert set(out) == {"climatology", "persistence"}
    assert all(len(v) == len(test) for v in out.values())
    assert np.all((out["climatology"] >= 0) & (out["climatology"] <= 1))
