"""Unit tests for outage.models.circuit_model on a tiny SYNTHETIC circuit_day table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from outage.config import DEFAULT_SETTINGS, Config, load_config
from outage.features import circuit_features as cf
from outage.models import circuit_model as cm
from outage.models.tuning import CalibratedClassifier

pytestmark = pytest.mark.unit

N_CIRCUITS = 12
TOP_N = 3
YEARS = (2021, 2022, 2023, 2024)


def make_config(root: Path, **extra: Any) -> Config:
    config = load_config(
        DEFAULT_SETTINGS,
        overrides={
            "paths": {"root": str(root)},
            "years": {
                "train": [2021, 2022, 2023],
                "test": [2024],
                "cv_validation_years": [2022, 2023],
            },
            "tuning": {
                "n_trials": 2,
                "timeout_minutes": 1,
                "max_boost_rounds": 50,
                "num_threads": 1,
            },
            "circuit_model": {"driver_top_n": TOP_N, "shap_sample": 400, **extra},
        },
    )
    config.ensure_dirs()
    return config


def make_circuit_day(seed: int = 0) -> pd.DataFrame:
    """12 circuits x 90 days x 4 years with a signal in gusts, m1_prob and the AMI sag trend."""
    rng = np.random.default_rng(seed)
    ids = [f"C{i:02d}" for i in range(N_CIRCUITS)]
    frames = []
    for year in YEARS:
        days = pd.date_range(f"{year}-06-01", periods=90)
        frames.append(
            pd.DataFrame(
                {
                    "circuit_id": np.repeat(ids, len(days)),
                    "date": np.tile(days, N_CIRCUITS),
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    n = len(df)
    for name in cf.M5_FEATURES:
        df[name] = rng.normal(size=n).astype(np.float32)
    df["has_ami"] = (df["circuit_id"] != "C11").astype(np.int8)
    df.loc[df["has_ami"] == 0, cf.AMI_FEATURES] = np.nan
    logit = 1.2 * df["fc1_gust_max_mph"] + 0.8 * df["m1_prob"] + 1.0 * df["sag_count_7d"].fillna(0)
    prob = 1 / (1 + np.exp(-(logit - 2.0)))
    y = (rng.random(n) < prob).astype(np.int8)
    df["y_single"] = y
    df["n_singles"] = (y * (1 + rng.poisson(0.5, n))).astype(np.float32)
    df["n_hidden_singles"] = (df["n_singles"] * (rng.random(n) < 0.3)).astype(np.float32)
    df["county_fips"] = "26163"
    df["circuit_id"] = pd.Categorical(df["circuit_id"], categories=ids)
    return df


def write_inputs(config: Config, day: pd.DataFrame) -> None:
    ids = [f"C{i:02d}" for i in range(N_CIRCUITS)]
    pd.DataFrame({"circuit_id": ids, "has_ami": [1] * N_CIRCUITS}).to_parquet(
        config.processed / "circuits.parquet", index=False
    )
    day.to_parquet(config.processed / cf.OUT_FILE, index=False)


@pytest.fixture(scope="module")
def fitted(tmp_path_factory: pytest.TempPathFactory) -> tuple[Config, dict[str, Any], pd.DataFrame]:
    """Run circuit_model.run once; the tests below only read its outputs."""
    # Arrange
    config = make_config(tmp_path_factory.mktemp("circuit_model"))
    day = make_circuit_day()
    write_inputs(config, day)
    # Act
    summary = cm.run(config)
    return config, summary, day


# ------------------------------------------------------------------------------ helpers


def test_tuning_sample_keeps_all_positives_and_weights_negatives() -> None:
    # Arrange
    y = np.zeros(10_000, dtype=int)
    y[::50] = 1
    # Act
    idx, weight = cm.tuning_sample(y, 0.2, seed=3)
    again, _ = cm.tuning_sample(y, 0.2, seed=3)
    # Assert
    assert set(np.flatnonzero(y)) <= set(idx)
    assert np.array_equal(idx, again)
    negatives = y[idx] == 0
    assert abs(negatives.sum() / (y == 0).sum() - 0.2) < 0.02
    assert np.all(weight[~negatives] == 1.0)
    assert np.all(weight[negatives] == pytest.approx(5.0))
    assert np.all(np.diff(idx) > 0)


def test_tuning_sample_rate_one_keeps_everything() -> None:
    # Arrange
    y = np.array([0, 1, 0, 0, 1])
    # Act
    idx, weight = cm.tuning_sample(y, 1.0, seed=0)
    # Assert
    assert idx.tolist() == [0, 1, 2, 3, 4]
    assert np.all(weight == 1.0)


@pytest.mark.parametrize("rate", [0.0, -0.1, 1.5])
def test_tuning_sample_rejects_bad_rate(rate: float) -> None:
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="neg_rate"):
        cm.tuning_sample(np.array([0, 1]), rate, seed=0)


def test_driver_columns_leave_everything_blank_when_top_n_is_zero() -> None:
    # Arrange
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {"fc1_gust_max_mph": rng.uniform(10, 70, 60), "leaf_on": rng.integers(0, 2, 60)}
    )
    y = (X["fc1_gust_max_mph"] > 40).astype(int)
    booster = lgb.train(
        {"objective": "binary", "verbose": -1, "min_data_in_leaf": 5},
        lgb.Dataset(X, label=y),
        num_boost_round=5,
    )
    dates = pd.Series(np.repeat(pd.date_range("2024-06-01", periods=3), 20))
    raw = booster.predict(X)
    # Act
    none = cm._driver_columns(booster, X, dates, raw, top_n=0)
    some = cm._driver_columns(booster, X, dates, raw, top_n=2)
    # Assert
    assert all((col == "").all() for col in none.values())
    assert (some["driver_1"] != "").sum() <= 3 * 2
    assert (some["driver_1"] != "").sum() > 0


# ------------------------------------------------------------------------------ errors


def test_run_names_the_step_when_inputs_are_missing(cfg: Config) -> None:
    # Arrange / Act / Assert
    with pytest.raises(FileNotFoundError, match="train-circuit"):
        cm.run(cfg)
    pd.DataFrame({"circuit_id": ["C00"], "has_ami": [1]}).to_parquet(
        cfg.processed / cf.OUT_FILE, index=False
    )
    with pytest.raises(FileNotFoundError, match="synth"):
        cm.run(cfg)


def test_run_rejects_a_table_without_test_rows(tmp_path: Path) -> None:
    # Arrange
    config = make_config(tmp_path)
    day = make_circuit_day()
    write_inputs(config, day[day["date"].dt.year < 2024])
    # Act / Assert
    with pytest.raises(ValueError, match="no training rows or no test rows"):
        cm.run(config)


# ------------------------------------------------------------------------------ outputs


def test_metrics_json_has_expected_structure(fitted: Any) -> None:
    # Arrange
    config, summary, _ = fitted
    # Act
    payload = json.loads((config.models_dir / cm.METRICS_FILE).read_text(encoding="utf-8"))
    # Assert
    assert set(payload) == {"models", "ami_uplift", "notes"}
    assert payload["notes"] == cm.NOTES
    assert set(payload["models"]) == {"M4", "M5", "M5_cov50"}
    assert set(payload["ami_uplift"]) == {"pr_auc_delta", "capture_top_5pct_delta"}
    assert summary["ami_uplift"] == payload["ami_uplift"]
    for name, entry in payload["models"].items():
        for key in (
            "pr_auc",
            "roc_auc",
            "brier",
            "base_rate",
            "capture",
            "capture_hidden",
            "reliability",
            "tuned_pr_auc",
            "default_pr_auc",
            "best_params_file",
            "top_features",
        ):
            assert key in entry, (name, key)
        assert set(entry["capture"]) == {"top_1pct", "top_5pct", "top_10pct"}
        assert set(entry["capture_hidden"]) == {"top_1pct", "top_5pct", "top_10pct"}
        assert 0 < entry["pr_auc"] <= 1
        assert 0 <= entry["brier"] <= 1
        assert 1 <= len(entry["top_features"]) <= cm.TOP_FEATURES
        assert set(entry["top_features"][0]) == {"feature", "mean_abs_shap"}
        assert (config.models_dir / entry["best_params_file"]).is_file()
    delta = payload["models"]["M5"]["pr_auc"] - payload["models"]["M4"]["pr_auc"]
    assert payload["ami_uplift"]["pr_auc_delta"] == pytest.approx(delta)


def test_m4_never_sees_ami_and_cov50_shares_m5_params(fitted: Any) -> None:
    # Arrange
    config, _, _ = fitted
    payload = json.loads((config.models_dir / cm.METRICS_FILE).read_text(encoding="utf-8"))[
        "models"
    ]
    # Act
    m4 = CalibratedClassifier.load(config.models_dir / "m4")
    m5 = CalibratedClassifier.load(config.models_dir / "m5")
    cov50 = CalibratedClassifier.load(config.models_dir / "m5_cov50")
    # Assert
    assert m4.booster.feature_name() == cf.M4_FEATURES
    assert m5.booster.feature_name() == cf.M5_FEATURES
    assert cov50.booster.feature_name() == cf.M5_FEATURES
    assert payload["M5_cov50"]["best_params_file"] == payload["M5"]["best_params_file"]
    assert (config.models_dir / "m4_best_params.json").is_file()
    assert not (config.models_dir / "m5_cov50_best_params.json").exists()
    assert payload["M4"]["n_features"] == len(cf.M4_FEATURES)


def test_saved_models_reproduce_the_prediction_table(fitted: Any) -> None:
    # Arrange
    config, _, day = fitted
    preds = pd.read_parquet(config.processed / cm.PREDICTIONS_FILE)
    test = day[day["date"].dt.year == 2024].reset_index(drop=True)
    model = CalibratedClassifier.load(config.models_dir / "m4")
    # Act
    expected = model.predict(test[cf.M4_FEATURES])
    got = preds[preds["model"] == "M4"].reset_index(drop=True)
    # Assert
    assert np.allclose(got["risk"].to_numpy(), expected, atol=1e-6)
    assert got["circuit_id"].tolist() == test["circuit_id"].astype(str).tolist()
    assert (got["date"].to_numpy() == test["date"].to_numpy()).all()


def test_prediction_table_covers_test_period_for_three_models(fitted: Any) -> None:
    # Arrange
    config, summary, day = fitted
    # Act
    preds = pd.read_parquet(config.processed / cm.PREDICTIONS_FILE)
    n_test = int((day["date"].dt.year == 2024).sum())
    # Assert
    assert list(preds.columns) == [
        "circuit_id",
        "date",
        "model",
        "risk",
        "driver_1",
        "driver_2",
        "driver_3",
    ]
    assert set(preds["model"]) == {"M4", "M5", "M5_cov50"}
    assert len(preds) == 3 * n_test == 3 * summary["test_rows"]
    assert preds["date"].dt.year.eq(2024).all()
    assert preds["risk"].between(0, 1).all()
    assert preds["risk"].dtype == np.float32


def test_drivers_only_for_each_days_top_circuits(fitted: Any) -> None:
    # Arrange
    config, _, _ = fitted
    preds = pd.read_parquet(config.processed / cm.PREDICTIONS_FILE)
    m5 = preds[preds["model"] == "M5"]
    # Act
    filled = m5[m5["driver_1"] != ""]
    per_day = filled.groupby("date").size()
    # Assert
    assert len(filled) > 0
    assert per_day.max() <= TOP_N
    assert filled["risk"].mean() > m5.loc[m5["driver_1"] == "", "risk"].mean()
    assert len(filled) <= TOP_N * m5["date"].nunique()


def test_cov50_predictions_differ_from_full_ami(fitted: Any) -> None:
    # Arrange
    config, _, _ = fitted
    preds = pd.read_parquet(config.processed / cm.PREDICTIONS_FILE)
    # Act
    m5 = preds[preds["model"] == "M5"]["risk"].to_numpy()
    cov = preds[preds["model"] == "M5_cov50"]["risk"].to_numpy()
    # Assert
    assert not np.allclose(m5, cov)


def test_summary_reports_pr_auc_per_model(fitted: Any) -> None:
    # Arrange
    config, summary, day = fitted
    # Act / Assert
    assert set(summary["pr_auc"]) == {"M4", "M5", "M5_cov50"}
    assert summary["train_rows"] == int((day["date"].dt.year < 2024).sum())
    assert Path(summary["metrics_path"]).is_file()
    assert Path(summary["predictions_path"]).is_file()


def test_tuning_study_uses_the_same_sample_size_for_m4_and_m5(fitted: Any) -> None:
    # Arrange
    config, _, day = fitted
    # Act
    m4 = json.loads((config.models_dir / "m4_best_params.json").read_text(encoding="utf-8"))
    m5 = json.loads((config.models_dir / "m5_best_params.json").read_text(encoding="utf-8"))
    # Assert: identical fold sizes -> identical sampled rows, identical budgets
    assert m4["folds"] == m5["folds"]
    assert m4["n_trials"] == m5["n_trials"] == 2
    train = day[day["date"].dt.year < 2024]
    assert sum(f["n_valid"] for f in m4["folds"]) < len(train)
