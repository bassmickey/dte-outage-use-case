"""Unit tests for outage.models.circuit_model on a tiny SYNTHETIC circuit_day table."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from outage.config import DEFAULT_SETTINGS, Config, load_config
from outage.features import circuit_features as cf
from outage.models import circuit_model as cm
from outage.models import evaluate
from outage.models.tuning import CalibratedClassifier

pytestmark = pytest.mark.unit

N_CIRCUITS = 12
TOP_N = 3
YEARS = (2021, 2022, 2023, 2024)
HIDDEN_NAMES = ("rate_observed", "rate_dayahead")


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


def make_hidden(day: pd.DataFrame, seed: int = 1) -> pd.DataFrame:
    """SYNTHETIC expected_rate_hidden rows for the test year: a rate that tracks the outcome."""
    rng = np.random.default_rng(seed)
    test = day[day["date"].dt.year == 2024]
    logit = 1.2 * test["fc1_gust_max_mph"] + 0.8 * test["m1_prob"] + test["sag_count_7d"].fillna(0)
    observed = np.exp(logit.to_numpy(dtype=float) - 2.0)
    dayahead = observed * np.exp(rng.normal(0.0, 0.1, len(observed)))
    return pd.DataFrame(
        {
            "circuit_id": test["circuit_id"].astype(str).to_numpy(),
            "date": test["date"].to_numpy(),
            "rate_observed": observed.astype(np.float32),
            "rate_dayahead": dayahead.astype(np.float32),
        }
    )


def write_inputs(config: Config, day: pd.DataFrame) -> None:
    ids = [f"C{i:02d}" for i in range(N_CIRCUITS)]
    pd.DataFrame({"circuit_id": ids, "has_ami": [1] * N_CIRCUITS}).to_parquet(
        config.processed / "circuits.parquet", index=False
    )
    day.to_parquet(config.processed / cf.OUT_FILE, index=False)


@pytest.fixture(scope="module")
def fitted(tmp_path_factory: pytest.TempPathFactory) -> tuple[Config, dict[str, Any], pd.DataFrame]:
    """Run circuit_model.run once (with the hidden rates present); the tests read its outputs."""
    # Arrange
    config = make_config(tmp_path_factory.mktemp("circuit_model"))
    day = make_circuit_day()
    write_inputs(config, day)
    make_hidden(day).to_parquet(config.processed / cm.HIDDEN_FILE, index=False)
    # Act
    summary = cm.run(config)
    return config, summary, day


def _block(pr: float, roc: float, brier: float, cap: float, hidden_cap: float) -> dict[str, Any]:
    """A metrics block shaped like the one ``_evaluate`` writes (only the keys the deltas read)."""
    return {
        "pr_auc": pr,
        "roc_auc": roc,
        "brier": brier,
        "capture": {"top_1pct": cap / 2, "top_5pct": cap, "top_10pct": 2 * cap},
        "capture_hidden": {
            "top_1pct": hidden_cap / 2,
            "top_5pct": hidden_cap,
            "top_10pct": 2 * hidden_cap,
        },
    }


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


# ------------------------------------------------------------------------------ ablation sets


def test_five_models_use_the_ablation_feature_sets() -> None:
    # Arrange
    base = set(cf.M4_BASE_FEATURES)
    condition = set(cf.CONDITION_FEATURES)
    ami = set(cf.AMI_FEATURES)
    # Act
    sets = {name: set(cm.FEATURES[name]) for name in cm.MODELS}
    # Assert
    assert cm.MODELS == ("M4_base", "M4", "M5_base", "M5", "M5_cov50")
    assert cm.APP_MODELS == ("M4", "M5", "M5_cov50")
    assert sets["M4_base"] == base
    assert sets["M4"] == base | condition
    assert sets["M5_base"] == base | ami
    assert sets["M5"] == base | condition | ami
    assert sets["M5_cov50"] == sets["M5"]
    assert not condition & base
    assert not ami & base


def test_no_feature_list_contains_hidden_columns() -> None:
    # Arrange
    hidden = set(cf.HIDDEN_COLUMNS) | set(HIDDEN_NAMES)
    # Act
    leaks = {name: sorted(set(cm.FEATURES[name]) & hidden) for name in cm.MODELS}
    # Assert
    assert all(found == [] for found in leaks.values()), leaks
    assert {"rate_observed", "rate_dayahead"} <= cf.HIDDEN_COLUMNS


def test_check_features_refuses_hidden_columns() -> None:
    # Arrange
    features = ["fc1_gust_max_mph", "rate_observed"]
    # Act / Assert
    with pytest.raises(ValueError, match="rate_observed"):
        cm._check_features("M4", features)
    cm._check_features("M4", ["fc1_gust_max_mph"])


# ------------------------------------------------------------------------------ condition uplift


def test_condition_uplift_is_model_minus_base() -> None:
    # Arrange
    metrics = {
        "M4_base": _block(0.20, 0.70, 0.060, 0.10, 0.08),
        "M4": _block(0.25, 0.74, 0.055, 0.14, 0.09),
        "M5_base": _block(0.30, 0.78, 0.050, 0.20, 0.10),
        "M5": _block(0.33, 0.80, 0.048, 0.22, 0.12),
    }
    # Act
    uplift = cm.condition_uplift(metrics)
    # Assert
    assert set(uplift) == {"M4_vs_M4_base", "M5_vs_M5_base"}
    m4 = uplift["M4_vs_M4_base"]
    assert set(m4) == {
        "pr_auc_delta",
        "roc_auc_delta",
        "brier_delta",
        "capture_top_1pct_delta",
        "capture_top_5pct_delta",
        "capture_top_10pct_delta",
        "capture_hidden_top_1pct_delta",
        "capture_hidden_top_5pct_delta",
        "capture_hidden_top_10pct_delta",
    }
    assert m4["pr_auc_delta"] == pytest.approx(0.05)
    assert m4["roc_auc_delta"] == pytest.approx(0.04)
    assert m4["brier_delta"] == pytest.approx(-0.005)
    assert m4["capture_top_5pct_delta"] == pytest.approx(0.04)
    assert m4["capture_hidden_top_5pct_delta"] == pytest.approx(0.01)
    assert uplift["M5_vs_M5_base"]["pr_auc_delta"] == pytest.approx(0.03)
    assert uplift["M5_vs_M5_base"]["brier_delta"] == pytest.approx(-0.002)


def test_condition_uplift_is_nan_when_either_side_is_missing() -> None:
    # Arrange
    metrics = {
        "M4_base": _block(float("nan"), 0.70, 0.06, 0.10, 0.08),
        "M4": _block(0.25, 0.74, 0.055, 0.14, 0.09),
        "M5_base": _block(0.30, 0.78, 0.05, 0.20, 0.10),
        "M5": _block(0.33, 0.80, 0.048, float("nan"), 0.12),
    }
    # Act
    uplift = cm.condition_uplift(metrics)
    # Assert
    assert math.isnan(uplift["M4_vs_M4_base"]["pr_auc_delta"])
    assert math.isnan(uplift["M5_vs_M5_base"]["capture_top_5pct_delta"])
    assert uplift["M4_vs_M4_base"]["roc_auc_delta"] == pytest.approx(0.04)


# ------------------------------------------------------------------------------ generator ceiling


def _ceiling_frame(seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """A small test frame (3 circuits x 20 days) and outcomes that track a latent rate."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-06-01", periods=20)
    test = pd.DataFrame(
        {
            "circuit_id": pd.Categorical(np.repeat(["A", "B", "C"], len(dates))),
            "date": np.tile(dates, 3),
        }
    )
    rate = rng.uniform(0.01, 1.5, len(test))
    test["y_single"] = (rng.random(len(test)) < 1 - np.exp(-rate)).astype(np.int8)
    return test, rate


def _hidden_for(test: pd.DataFrame, rate: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "circuit_id": test["circuit_id"].astype(str).to_numpy(),
            "date": test["date"].to_numpy(),
            "rate_observed": rate.astype(np.float32),
            "rate_dayahead": (rate * 0.5).astype(np.float32),
        }
    )


def test_generator_ceiling_is_none_when_the_hidden_file_is_missing(
    cfg: Config, caplog: pytest.LogCaptureFixture
) -> None:
    # Arrange
    test, _ = _ceiling_frame()
    caplog.set_level(logging.WARNING, logger="outage.models.circuit_model")
    # Act
    ceiling = cm.generator_ceiling(cfg, test)
    # Assert
    assert ceiling is None
    assert "generator ceiling is None" in caplog.text


def test_generator_ceiling_scores_only_joined_test_rows(cfg: Config) -> None:
    # Arrange
    test, rate = _ceiling_frame()
    hidden = _hidden_for(test, rate)
    hidden.loc[hidden.index[:5], "rate_dayahead"] = np.nan  # dropped: one side missing
    stray = pd.DataFrame(  # rows the test set does not have are ignored
        {
            "circuit_id": ["Z"],
            "date": [pd.Timestamp("2024-06-01")],
            "rate_observed": [9.0],
            "rate_dayahead": [9.0],
        }
    )
    pd.concat([hidden, stray], ignore_index=True).to_parquet(
        cfg.processed / cm.HIDDEN_FILE, index=False
    )
    # Act
    ceiling = cm.generator_ceiling(cfg, test)
    # Assert
    keep = np.ones(len(test), dtype=bool)
    keep[:5] = False
    y = test["y_single"].to_numpy()[keep]
    expected_obs = evaluate.classification_metrics(y, 1 - np.exp(-rate[keep]))
    assert ceiling["n_rows"] == int(keep.sum()) == 55
    assert ceiling["base_rate"] == pytest.approx(expected_obs["base_rate"])
    assert ceiling["observed"]["pr_auc"] == pytest.approx(expected_obs["pr_auc"])
    assert ceiling["observed"]["roc_auc"] == pytest.approx(expected_obs["roc_auc"])
    # The transform is monotone, so ROC-AUC equals the raw-rate ROC-AUC
    assert ceiling["observed"]["roc_auc"] == pytest.approx(roc_auc_score(y, rate[keep]))
    assert ceiling["dayahead"]["roc_auc"] == pytest.approx(roc_auc_score(y, rate[keep] * 0.5))
    assert 0 < ceiling["dayahead"]["pr_auc"] <= 1


def test_generator_ceiling_with_no_overlap_is_empty_not_an_error(cfg: Config) -> None:
    # Arrange
    test, rate = _ceiling_frame()
    hidden = _hidden_for(test, rate)
    hidden["date"] = hidden["date"] + pd.Timedelta(days=400)
    hidden.to_parquet(cfg.processed / cm.HIDDEN_FILE, index=False)
    # Act
    ceiling = cm.generator_ceiling(cfg, test)
    # Assert
    assert ceiling["n_rows"] == 0
    assert math.isnan(ceiling["observed"]["pr_auc"])
    assert math.isnan(ceiling["base_rate"])


def test_generator_ceiling_rejects_duplicate_hidden_keys(cfg: Config) -> None:
    # Arrange
    test, rate = _ceiling_frame()
    hidden = pd.concat([_hidden_for(test, rate)] * 2, ignore_index=True)
    hidden.to_parquet(cfg.processed / cm.HIDDEN_FILE, index=False)
    # Act / Assert
    with pytest.raises(pd.errors.MergeError):
        cm.generator_ceiling(cfg, test)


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
    assert set(payload) == {
        "models",
        "ami_uplift",
        "condition_uplift",
        "generator_ceiling",
        "notes",
    }
    assert payload["notes"] == cm.NOTES
    assert set(payload["models"]) == set(cm.MODELS)
    assert set(payload["ami_uplift"]) == {"pr_auc_delta", "capture_top_5pct_delta"}
    assert summary["ami_uplift"] == payload["ami_uplift"]
    assert summary["condition_uplift"] == payload["condition_uplift"]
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


def test_condition_uplift_in_run_matches_the_metrics(fitted: Any) -> None:
    # Arrange
    config, _, _ = fitted
    payload = json.loads((config.models_dir / cm.METRICS_FILE).read_text(encoding="utf-8"))
    # Act
    models, uplift = payload["models"], payload["condition_uplift"]
    # Assert
    assert set(uplift) == {"M4_vs_M4_base", "M5_vs_M5_base"}
    pr_m4 = models["M4"]["pr_auc"] - models["M4_base"]["pr_auc"]
    assert uplift["M4_vs_M4_base"]["pr_auc_delta"] == pytest.approx(pr_m4)
    cap5 = models["M5"]["capture"]["top_5pct"] - models["M5_base"]["capture"]["top_5pct"]
    assert uplift["M5_vs_M5_base"]["capture_top_5pct_delta"] == pytest.approx(cap5)


def test_generator_ceiling_block_is_written_when_the_hidden_file_exists(fitted: Any) -> None:
    # Arrange
    config, summary, _ = fitted
    # Act
    payload = json.loads((config.models_dir / cm.METRICS_FILE).read_text(encoding="utf-8"))
    ceiling = payload["generator_ceiling"]
    # Assert
    assert set(ceiling) == {"n_rows", "base_rate", "observed", "dayahead"}
    assert ceiling["n_rows"] == summary["test_rows"]
    assert set(ceiling["observed"]) == {"pr_auc", "roc_auc"}
    assert 0 < ceiling["observed"]["pr_auc"] <= 1
    assert 0 < ceiling["dayahead"]["roc_auc"] <= 1


def test_m4_and_m5_base_models_never_see_ami_or_condition(fitted: Any) -> None:
    # Arrange
    config, _, _ = fitted
    payload = json.loads((config.models_dir / cm.METRICS_FILE).read_text(encoding="utf-8"))[
        "models"
    ]
    # Act
    boosters = {
        name: CalibratedClassifier.load(config.models_dir / name.lower()).booster
        for name in cm.MODELS
    }
    # Assert
    assert boosters["M4_base"].feature_name() == cf.M4_BASE_FEATURES
    assert boosters["M4"].feature_name() == cf.M4_FEATURES
    assert boosters["M5_base"].feature_name() == cf.M5_BASE_FEATURES
    assert boosters["M5"].feature_name() == cf.M5_FEATURES
    assert boosters["M5_cov50"].feature_name() == cf.M5_FEATURES
    for name, booster in boosters.items():
        assert not set(booster.feature_name()) & (cf.HIDDEN_COLUMNS | set(HIDDEN_NAMES)), name
    assert payload["M4_base"]["n_features"] == len(cf.M4_BASE_FEATURES)
    assert payload["M4"]["n_features"] == len(cf.M4_FEATURES)
    assert payload["M4_base"]["best_params_file"] == "m4_base_best_params.json"


def test_cov50_shares_m5_params_and_no_own_tuning_file(fitted: Any) -> None:
    # Arrange
    config, _, _ = fitted
    payload = json.loads((config.models_dir / cm.METRICS_FILE).read_text(encoding="utf-8"))[
        "models"
    ]
    # Act / Assert
    assert payload["M5_cov50"]["best_params_file"] == payload["M5"]["best_params_file"]
    assert (config.models_dir / "m4_best_params.json").is_file()
    assert not (config.models_dir / "m5_cov50_best_params.json").exists()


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


def test_prediction_table_covers_test_period_for_app_models_only(fitted: Any) -> None:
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
    assert set(preds["model"]) == set(cm.APP_MODELS) == {"M4", "M5", "M5_cov50"}
    assert set(preds["model"].cat.categories) == set(cm.APP_MODELS)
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
    assert set(summary["pr_auc"]) == set(cm.MODELS)
    assert summary["train_rows"] == int((day["date"].dt.year < 2024).sum())
    assert Path(summary["metrics_path"]).is_file()
    assert Path(summary["predictions_path"]).is_file()


def test_tuning_study_uses_the_same_budget_and_sample_for_every_tuned_model(
    fitted: Any,
) -> None:
    # Arrange
    config, _, day = fitted
    tuned = ("m4_base", "m4", "m5_base", "m5")
    # Act
    params = {
        tag: json.loads((config.models_dir / f"{tag}_best_params.json").read_text(encoding="utf-8"))
        for tag in tuned
    }
    # Assert: identical fold sizes -> identical sampled rows, identical budgets
    folds = params["m4"]["folds"]
    assert all(p["folds"] == folds for p in params.values())
    assert all(p["n_trials"] == 2 for p in params.values())
    train = day[day["date"].dt.year < 2024]
    assert sum(f["n_valid"] for f in folds) < len(train)
