"""Unit tests for outage.models.tuning (shared LightGBM tuning, final fit, calibration)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pytest

from outage.config import Config, deep_merge
from outage.models import tuning

pytestmark = pytest.mark.unit

TEST_YEARS = [2024, 2025]
VALIDATION_YEARS = [2021, 2022, 2023]


def make_data(task: str = "binary", seed: int = 0) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Daily rows 2019-2025 with four features and a learnable target."""
    rng = np.random.default_rng(seed)
    dates = pd.Series(pd.date_range("2019-01-01", "2025-12-31", freq="D"), name="date")
    X = pd.DataFrame(rng.normal(size=(len(dates), 4)), columns=["a", "b", "c", "d"])
    signal = 1.5 * X["a"] - 1.0 * X["b"]
    if task == "binary":
        y = pd.Series(rng.random(len(X)) < 1 / (1 + np.exp(-(signal - 1.5))), name="y").astype(int)
    elif task == "mae":
        y = pd.Series(signal + rng.normal(scale=0.3, size=len(X)), name="y")
    else:
        y = pd.Series(rng.poisson(np.exp(0.5 * signal)), name="y").astype(float)
    return X, y, dates


class FakeTrial:
    """Minimal trial that records reports and prunes on demand."""

    def __init__(self, prune_at: int | None = None) -> None:
        self.prune_at = prune_at
        self.reports: list[tuple[int, float]] = []

    def report(self, value: float, step: int) -> None:
        self.reports.append((step, value))

    def should_prune(self) -> bool:
        return self.prune_at is not None and self.reports[-1][0] >= self.prune_at


def with_trials(cfg: Config, n_trials: int) -> Config:
    return dataclasses.replace(
        cfg, settings=deep_merge(cfg.settings, {"tuning": {"n_trials": n_trials}})
    )


# ---------------------------------------------------------------- folds


def test_folds_never_validate_before_training_and_exclude_test_years() -> None:
    # Arrange
    _, _, dates = make_data()
    years = dates.dt.year.to_numpy()
    # Act
    folds = tuning.expanding_folds(dates, VALIDATION_YEARS, TEST_YEARS)
    # Assert
    assert len(folds) == 3
    for (train, valid), year in zip(folds, VALIDATION_YEARS, strict=True):
        assert dates.iloc[train].max() < dates.iloc[valid].min()
        assert set(years[valid]) == {year}
        assert years[train].min() == 2019
        assert years[train].max() == year - 1
        assert not np.isin(years[train], TEST_YEARS).any()
        assert not np.isin(years[valid], TEST_YEARS).any()


def test_folds_raise_when_validation_year_is_a_test_year() -> None:
    # Arrange
    _, _, dates = make_data()
    # Act / Assert
    with pytest.raises(ValueError, match="test years"):
        tuning.expanding_folds(dates, [2023, 2024], TEST_YEARS)


def test_folds_skip_empty_years_and_raise_when_nothing_is_usable() -> None:
    # Arrange
    dates = pd.Series(pd.to_datetime(["2022-03-01", "2022-04-01", "2023-05-01"]))
    # Act
    folds = tuning.expanding_folds(dates, [2021, 2022, 2023], TEST_YEARS)
    # Assert
    assert len(folds) == 1
    assert folds[0][1].tolist() == [2]
    with pytest.raises(ValueError, match="no usable"):
        tuning.expanding_folds(dates, [2019], TEST_YEARS)


def test_folds_return_positions_for_a_non_default_index() -> None:
    # Arrange
    dates = pd.Series(pd.date_range("2020-06-01", periods=800, freq="D"))
    dates.index = dates.index + 100
    # Act
    folds = tuning.expanding_folds(dates, [2022], TEST_YEARS)
    # Assert
    assert folds[0][0].min() == 0  # positions, not labels


# ---------------------------------------------------------------- params and space


def test_default_params_are_deterministic_and_task_specific() -> None:
    # Arrange / Act
    params = {task: tuning.default_params(task) for task in tuning.TASKS}
    # Assert
    for p in params.values():
        assert p["verbosity"] == -1
        assert p["deterministic"] is True
        assert 1 <= p["num_threads"] <= 4
    assert params["binary"]["objective"] == "binary"
    assert params["mae"]["objective"] == "regression_l1"
    assert "tweedie_variance_power" in params["tweedie"]
    assert "tweedie_variance_power" not in params["poisson"]


def test_unknown_task_is_rejected_everywhere() -> None:
    # Arrange
    trial = optuna.create_study().ask()
    calls = (
        lambda: tuning.default_params("gamma"),
        lambda: tuning.metric("gamma", [1], [1]),
        lambda: tuning.search_space(trial, "gamma"),
        lambda: tuning.is_higher_better("gamma"),
    )
    # Act / Assert
    for call in calls:
        with pytest.raises(ValueError, match="unknown task"):
            call()


@pytest.mark.parametrize("task", tuning.TASKS)
def test_search_space_keys_and_ranges_per_task(task: str) -> None:
    # Arrange
    trial = optuna.create_study().ask()
    # Act
    params = tuning.search_space(trial, task)
    # Assert
    common = {
        "num_leaves",
        "learning_rate",
        "min_child_samples",
        "feature_fraction",
        "bagging_fraction",
        "bagging_freq",
        "lambda_l1",
        "lambda_l2",
        "max_depth",
    }
    assert common <= set(params)
    assert ("scale_pos_weight" in params) == (task == "binary")
    assert ("tweedie_variance_power" in params) == (task == "tweedie")
    assert 15 <= params["num_leaves"] <= 255
    assert 0.01 <= params["learning_rate"] <= 0.2
    assert 10 <= params["min_child_samples"] <= 500
    assert params["bagging_freq"] == 1
    assert params["max_depth"] in [-1, *range(4, 13)]
    if task == "binary":
        assert 1.0 <= params["scale_pos_weight"] <= 50.0
    if task == "tweedie":
        assert 1.1 <= params["tweedie_variance_power"] <= 1.9


# ---------------------------------------------------------------- metrics


def test_metric_direction_for_every_task() -> None:
    # Arrange
    y_bin = np.array([0, 0, 1, 1, 0, 1])
    good_p = np.array([0.1, 0.2, 0.9, 0.8, 0.1, 0.7])
    bad_p = good_p[::-1]
    y_cnt = np.array([0.0, 1.0, 3.0, 5.0])
    good_c = np.array([0.1, 1.2, 2.8, 5.1])
    bad_c = np.array([5.0, 3.0, 1.0, 0.1])
    # Act / Assert
    assert tuning.is_higher_better("binary")
    assert tuning.metric("binary", y_bin, good_p) > tuning.metric("binary", y_bin, bad_p)
    for task in ("poisson", "tweedie", "mae"):
        assert not tuning.is_higher_better(task)
        assert tuning.metric(task, y_cnt, good_c) < tuning.metric(task, y_cnt, bad_c)
    assert tuning.metric("mae", [1.0, 3.0], [2.0, 2.0]) == pytest.approx(1.0)


def test_metric_handles_zero_predictions_and_all_negative_labels() -> None:
    # Arrange
    y = np.array([0.0, 2.0, 0.0])
    zero_pred = np.zeros(3)
    # Act
    poisson = tuning.metric("poisson", y, zero_pred)
    tweedie = tuning.metric("tweedie", y, zero_pred, tweedie_variance_power=1.3)
    pr_auc = tuning.metric("binary", [0, 0, 0], [0.1, 0.2, 0.3])
    # Assert
    assert np.isfinite(poisson)
    assert np.isfinite(tweedie)
    assert pr_auc == 0.0


# ---------------------------------------------------------------- cv_score


@pytest.mark.parametrize("task", tuning.TASKS)
def test_cv_score_returns_oof_predictions_for_validation_rows_only(task: str) -> None:
    # Arrange
    X, y, dates = make_data(task)
    folds = tuning.expanding_folds(dates, VALIDATION_YEARS, TEST_YEARS)
    weight = np.ones(len(y)) if task == "mae" else None
    # Act
    score, iterations, oof = tuning.cv_score(
        tuning.default_params(task), X, y, folds, task, 10, 30, weight=weight
    )
    # Assert
    assert np.isfinite(score)
    assert len(iterations) == 3
    assert all(1 <= n <= 30 for n in iterations)
    expected_mask = np.zeros(len(y), dtype=bool)
    for _, valid in folds:
        expected_mask[valid] = True
    assert np.array_equal(~np.isnan(oof), expected_mask)
    assert not dates[~np.isnan(oof)].dt.year.isin(TEST_YEARS).any()
    if task == "binary":
        assert np.nanmin(oof) >= 0.0
        assert np.nanmax(oof) <= 1.0
        assert score > y[expected_mask].mean()  # beats the PR-AUC of a random scorer


def test_cv_score_accepts_numpy_inputs() -> None:
    # Arrange
    X, y, dates = make_data("mae")
    folds = tuning.expanding_folds(dates, [2022], TEST_YEARS)
    # Act
    score, _, oof = tuning.cv_score(
        tuning.default_params("mae"), X, y.to_numpy(), folds, "mae", 5, 10
    )
    # Assert
    assert np.isfinite(score)
    assert np.isfinite(oof).sum() > 0


def test_cv_score_reports_every_fold_and_prunes_when_told() -> None:
    # Arrange
    X, y, dates = make_data()
    folds = tuning.expanding_folds(dates, VALIDATION_YEARS, TEST_YEARS)
    keep, prune = FakeTrial(), FakeTrial(prune_at=1)
    params = tuning.default_params("binary")
    # Act
    tuning.cv_score(params, X, y, folds, "binary", 5, 10, trial=keep)
    with pytest.raises(optuna.TrialPruned):
        tuning.cv_score(params, X, y, folds, "binary", 5, 10, trial=prune)
    # Assert
    assert [step for step, _ in keep.reports] == [0, 1, 2]
    assert [step for step, _ in prune.reports] == [0, 1]


# ---------------------------------------------------------------- tune


def test_tune_writes_outputs_and_scores_default_on_same_folds(cfg: Config) -> None:
    # Arrange
    X, y, dates = make_data("poisson")
    # Act
    result = tuning.tune("m2_unit", X, y, dates, "poisson", cfg)
    # Assert
    params_json = cfg.models_dir / "m2_unit_best_params.json"
    trials_csv = cfg.models_dir / "m2_unit_trials.csv"
    payload = json.loads(params_json.read_text(encoding="utf-8"))
    assert {
        "best_params",
        "best_cv_score",
        "default_cv_score",
        "median_best_iteration",
        "n_trials",
        "task",
        "folds",
    } <= set(payload)
    assert payload["task"] == "poisson"
    assert payload["n_trials"] == 2
    assert [f["validation_year"] for f in payload["folds"]] == VALIDATION_YEARS
    assert payload["best_params"]["objective"] == "poisson"
    assert len(pd.read_csv(trials_csv, encoding="utf-8")) == 2
    assert (cfg.models_dir / "optuna" / "m2_unit.db").is_file()
    assert result.best_score == pytest.approx(payload["best_cv_score"])
    assert result.default_score == pytest.approx(payload["default_cv_score"])
    assert result.best_score == pytest.approx(result.trials_df["value"].min())  # minimised
    assert 1 <= result.num_boost_round <= 50
    assert result.oof_mask.sum() == np.isfinite(result.oof_pred).sum() > 0
    assert not dates[result.oof_mask].dt.year.isin(TEST_YEARS).any()


def test_tune_resumes_and_extends_the_budget_without_rerunning_trials(cfg: Config) -> None:
    # Arrange
    X, y, dates = make_data("mae")
    first = tuning.tune("m3_unit", X, y, dates, "mae", cfg)
    # Act
    again = tuning.tune("m3_unit", X, y, dates, "mae", cfg)
    extended = tuning.tune("m3_unit", X, y, dates, "mae", with_trials(cfg, 3))
    # Assert
    assert len(first.trials_df) == 2
    assert len(again.trials_df) == 2  # no new trials on resume
    assert again.best_params == first.best_params
    assert again.best_score == pytest.approx(first.best_score)
    assert again.default_score == pytest.approx(first.default_score)
    assert np.allclose(again.oof_pred, first.oof_pred, equal_nan=True)
    assert len(extended.trials_df) == 3
    assert extended.best_score <= first.best_score + 1e-12  # minimised, so never worse


def test_tune_binary_maximises_pr_auc(cfg: Config) -> None:
    # Arrange
    X, y, dates = make_data("binary")
    # Act
    result = tuning.tune("m1_unit", X, y, dates, "binary", cfg)
    # Assert
    assert result.best_score == pytest.approx(result.trials_df["value"].max())
    assert "scale_pos_weight" in result.best_params


# ---------------------------------------------------------------- fit_final


def test_fit_final_refuses_test_year_dates() -> None:
    # Arrange
    X, y, dates = make_data("mae")
    # Act / Assert
    with pytest.raises(ValueError, match="test-year"):
        tuning.fit_final(X, y, {}, 5, "mae", dates=dates)


def test_fit_final_trains_on_training_years_with_weights() -> None:
    # Arrange
    X, y, dates = make_data("tweedie")
    train = (dates.dt.year <= 2023).to_numpy()
    params = {"tweedie_variance_power": 1.4, "num_leaves": 15}
    # Act
    booster = tuning.fit_final(
        X[train],
        y[train],
        params,
        7,
        "tweedie",
        weight=np.ones(train.sum()),
        dates=dates[train],
    )
    pred = booster.predict(X[~train])
    # Assert
    assert booster.num_trees() == 7
    assert (pred > 0).all()


# ---------------------------------------------------------------- calibration


def test_calibrator_is_monotone_clipped_and_ignores_nan_rows() -> None:
    # Arrange
    rng = np.random.default_rng(1)
    p = rng.random(500)
    y = (rng.random(500) < p**2).astype(int)
    oof = np.concatenate([p, np.full(50, np.nan)])
    y_all = np.concatenate([y, np.ones(50, dtype=int)])  # NaN rows must not influence the fit
    # Act
    calibrator = tuning.fit_calibrator(oof, y_all)
    grid = np.linspace(-0.5, 1.5, 200)
    out = calibrator.predict(grid)
    # Assert
    assert np.all(np.diff(out) >= 0)
    assert out.min() >= 0.0
    assert out.max() <= 1.0
    assert calibrator.predict([0.05])[0] < 0.2  # unaffected by the all-positive NaN rows
    with pytest.raises(ValueError, match="no out-of-fold"):
        tuning.fit_calibrator(np.full(3, np.nan), [0, 1, 0])


def test_calibrated_classifier_save_load_round_trip(tmp_path: Path) -> None:
    # Arrange
    X, y, dates = make_data("binary")
    train = (dates.dt.year <= 2023).to_numpy()
    booster = tuning.fit_final(X[train], y[train], {"num_leaves": 15}, 20, "binary")
    oof = booster.predict(X[train])
    model = tuning.CalibratedClassifier(booster, tuning.fit_calibrator(oof, y[train]))
    prefix = tmp_path / "models" / "m1.v1"
    # Act
    model.save(prefix)
    loaded = tuning.CalibratedClassifier.load(prefix)
    # Assert
    assert (tmp_path / "models" / "m1.v1.txt").is_file()
    curve_path = tmp_path / "models" / "m1.v1_calibration.json"
    assert set(json.loads(curve_path.read_text(encoding="utf-8"))) == {"x", "y"}
    assert np.array_equal(model.predict(X[~train]), loaded.predict(X[~train]))
    assert np.array_equal(model.predict_raw(X[~train]), loaded.predict_raw(X[~train]))
    assert np.all((loaded.predict(X) >= 0) & (loaded.predict(X) <= 1))


def test_configure_threads_applies_config_and_zero_means_automatic(cfg: Config) -> None:
    # Arrange
    auto = Config(
        settings={**cfg.settings, "tuning": {**cfg.get("tuning"), "num_threads": 0}},
        synthetic=cfg.synthetic,
        root=cfg.root,
    )
    # Act
    one = tuning.configure_threads(cfg)
    params_one = tuning.default_params("binary")
    zero = tuning.configure_threads(auto)
    params_auto = tuning.default_params("binary")
    # Assert
    assert one == 1 and params_one["num_threads"] == 1
    assert zero == 0 and 1 <= params_auto["num_threads"] <= 4


def test_tweedie_cv_is_scored_at_a_fixed_power_whatever_the_training_power() -> None:
    # Arrange
    rng = np.random.default_rng(3)
    dates = pd.Series(pd.date_range("2019-01-01", "2023-12-31", freq="3D"))
    X = pd.DataFrame({"a": rng.normal(size=len(dates))})
    y = rng.gamma(1.0, np.exp(X["a"])) * (rng.random(len(dates)) < 0.4)
    folds = tuning.expanding_folds(dates, [2022, 2023], [2024, 2025])
    # Act
    scores = {}
    for power in (1.1, 1.9):
        params = {"tweedie_variance_power": power, "num_threads": 1}
        mean, _, oof = tuning.cv_score(params, X, y, folds, "tweedie", 5, 30)
        expected = np.mean(
            [
                tuning.metric("tweedie", y[va], oof[va], tuning.SCORING_TWEEDIE_POWER)
                for _, va in folds
            ]
        )
        scores[power] = (mean, expected)
    # Assert
    for mean, expected in scores.values():
        assert mean == pytest.approx(expected)
    assert tuning.SCORING_TWEEDIE_POWER == tuning.DEFAULT_TWEEDIE_POWER
