"""Shared LightGBM hyperparameter tuning, final fitting and calibration for models M1-M5.

One implementation serves every model (see IMPLEMENTATION_PLAN.md section 6.3):

* ``TASKS`` -- ``binary`` (PR-AUC, higher is better), ``poisson`` and ``tweedie`` (mean deviance,
  lower is better), ``mae`` (LightGBM ``regression_l1`` objective, MAE, lower is better).
* ``expanding_folds`` -- expanding-window time-series folds, one validation year each. Rows in
  the test years (2024-2025) are never part of any fold.
* ``tune`` -- Optuna TPE + median pruning, resumable SQLite study under ``models/optuna/``.
  Scores the default parameters on the same folds, writes ``{name}_best_params.json`` and
  ``{name}_trials.csv`` and returns the out-of-fold predictions of the best parameters.
* ``fit_final`` -- retrain on all given (training-year) rows without early stopping.
* ``fit_calibrator`` / ``CalibratedClassifier`` -- isotonic calibration fitted on out-of-fold
  predictions only, saved as a LightGBM text model plus a JSON curve (no pickle).

The test period is never used for tuning, early stopping or calibration. Sample weights, when
given, apply to training rows only; validation scores are unweighted.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_poisson_deviance,
    mean_tweedie_deviance,
)

from outage.config import Config

logger = logging.getLogger(__name__)

optuna.logging.set_verbosity(optuna.logging.WARNING)

TASKS: tuple[str, ...] = ("binary", "poisson", "tweedie", "mae")
HIGHER_IS_BETTER: dict[str, bool] = {
    "binary": True,
    "poisson": False,
    "tweedie": False,
    "mae": False,
}
DEFAULT_TEST_YEARS: tuple[int, ...] = (2024, 2025)
DEFAULT_TWEEDIE_POWER = 1.5
# Tweedie deviance is always SCORED at this power. Deviances at different powers are on
# different scales, so scoring each trial at its own (tuned) power would reward high powers.
SCORING_TWEEDIE_POWER = DEFAULT_TWEEDIE_POWER
_PREDICTION_FLOOR = 1e-9
_THREADS: dict[str, int] = {"n": 0}  # 0 = automatic; set from config by configure_threads()

_OBJECTIVES: dict[str, tuple[str, str]] = {
    # task -> (LightGBM objective, LightGBM early-stopping metric)
    "binary": ("binary", "average_precision"),
    "poisson": ("poisson", "poisson"),
    "tweedie": ("tweedie", "tweedie"),
    "mae": ("regression_l1", "l1"),
}

Folds = list[tuple[np.ndarray, np.ndarray]]


def _check_task(task: str) -> None:
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")


def is_higher_better(task: str) -> bool:
    """True when a larger CV score is better for ``task`` (PR-AUC only)."""
    _check_task(task)
    return HIGHER_IS_BETTER[task]


def configure_threads(cfg: Config) -> int:
    """Apply ``tuning.num_threads`` (0 = automatic) to every later LightGBM fit; returns it."""
    _THREADS["n"] = max(0, int(cfg.get("tuning.num_threads", 0) or 0))
    return _THREADS["n"]


def num_threads() -> int:
    """LightGBM thread count: the configured value, else ``min(4, cpu_count)``."""
    return _THREADS["n"] or min(4, os.cpu_count() or 1)


def default_params(task: str) -> dict[str, Any]:
    """Sensible deterministic LightGBM parameters for ``task`` (also the tuning baseline)."""
    _check_task(task)
    objective, metric_name = _OBJECTIVES[task]
    params: dict[str, Any] = {
        "objective": objective,
        "metric": metric_name,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l1": 0.0,
        "lambda_l2": 1.0,
        "seed": 42,
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": num_threads(),
        "verbosity": -1,
    }
    if task == "tweedie":
        params["tweedie_variance_power"] = DEFAULT_TWEEDIE_POWER
    return params


def _years(dates: Iterable[Any] | pd.Series) -> np.ndarray:
    """Calendar year of every date as an int array (datetime-like input, any index)."""
    return pd.DatetimeIndex(pd.to_datetime(pd.Series(dates).to_numpy())).year.to_numpy()


def expanding_folds(
    dates: Iterable[Any] | pd.Series,
    validation_years: Sequence[int],
    test_years: Sequence[int],
) -> Folds:
    """Expanding-window folds: validate on year V, train on every earlier non-test year.

    Returns ``(train_positions, valid_positions)`` integer arrays per validation year, in the
    order given. Raises ``ValueError`` if a validation year is a test year or if no fold has
    both training and validation rows. Rows in ``test_years`` are never in any fold.
    """
    bad = sorted(set(validation_years) & set(test_years))
    if bad:
        raise ValueError(f"validation years {bad} are test years and must not be used for tuning")
    years = _years(dates)
    usable = ~np.isin(years, list(test_years))
    folds: Folds = []
    for year in validation_years:
        train = np.flatnonzero(usable & (years < year))
        valid = np.flatnonzero(usable & (years == year))
        if len(train) and len(valid):
            folds.append((train, valid))
        else:
            logger.warning("skipping validation year %s: no train or validation rows", year)
    if not folds:
        raise ValueError("no usable cross-validation folds for the given dates and years")
    return folds


def search_space(trial: optuna.trial.BaseTrial, task: str) -> dict[str, Any]:
    """Sample one parameter set from the section 6.3 search space for ``task``."""
    _check_task(task)
    params: dict[str, Any] = {
        "num_leaves": trial.suggest_int("num_leaves", 15, 255),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 500, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "bagging_freq": 1,
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
        "max_depth": trial.suggest_categorical("max_depth", [-1, *range(4, 13)]),
    }
    if task == "binary":
        params["scale_pos_weight"] = trial.suggest_float("scale_pos_weight", 1.0, 50.0)
    if task == "tweedie":
        params["tweedie_variance_power"] = trial.suggest_float("tweedie_variance_power", 1.1, 1.9)
    return params


def metric(
    task: str,
    y_true: Any,
    y_pred: Any,
    tweedie_variance_power: float = DEFAULT_TWEEDIE_POWER,
) -> float:
    """Validation score for ``task``: PR-AUC (binary), mean deviance (poisson, tweedie) or MAE."""
    _check_task(task)
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if task == "binary":
        if not (yt > 0).any():
            return 0.0
        return float(average_precision_score(yt > 0, yp))
    if task == "mae":
        return float(mean_absolute_error(yt, yp))
    yp = np.clip(yp, _PREDICTION_FLOOR, None)
    if task == "poisson":
        return float(mean_poisson_deviance(yt, yp))
    return float(mean_tweedie_deviance(yt, yp, power=tweedie_variance_power))


def _full_params(task: str, params: dict[str, Any] | None) -> dict[str, Any]:
    return {**default_params(task), **(params or {})}


def _subset(a: Any, idx: np.ndarray) -> Any:
    return a.iloc[idx] if hasattr(a, "iloc") else np.asarray(a)[idx]


def cv_score(
    params: dict[str, Any],
    X: pd.DataFrame,
    y: Any,
    folds: Folds,
    task: str,
    early_stopping_rounds: int,
    max_boost_rounds: int,
    weight: Any = None,
    trial: optuna.trial.BaseTrial | None = None,
) -> tuple[float, list[int], np.ndarray]:
    """Cross-validate ``params`` over ``folds`` with early stopping on each validation year.

    Returns ``(mean_score, best_iterations, oof_pred)``. ``oof_pred`` has one entry per row of
    ``X``: the out-of-fold prediction for validation rows, NaN elsewhere (raw probabilities
    for binary). If ``trial`` is given, each fold score is reported to it and
    ``optuna.TrialPruned`` is raised when the pruner says so.
    """
    _check_task(task)
    full = _full_params(task, params)
    y_arr = np.asarray(y, dtype=float)
    w_arr = None if weight is None else np.asarray(weight, dtype=float)
    power = SCORING_TWEEDIE_POWER  # fixed, whatever power the model trains with
    oof = np.full(len(y_arr), np.nan)
    scores: list[float] = []
    iterations: list[int] = []
    for step, (tr, va) in enumerate(folds):
        train_set = lgb.Dataset(
            _subset(X, tr), y_arr[tr], weight=None if w_arr is None else w_arr[tr]
        )
        valid_set = lgb.Dataset(_subset(X, va), y_arr[va], reference=train_set)
        booster = lgb.train(
            full,
            train_set,
            num_boost_round=max_boost_rounds,
            valid_sets=[valid_set],
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
        )
        best_iter = int(booster.best_iteration or booster.current_iteration())
        pred = booster.predict(_subset(X, va), num_iteration=best_iter)
        oof[va] = pred
        scores.append(metric(task, y_arr[va], pred, power))
        iterations.append(best_iter)
        if trial is not None:
            trial.report(scores[-1], step)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(scores)), iterations, oof


@dataclass
class TuneResult:
    """Outcome of :func:`tune` (all scores are mean CV scores over the same folds)."""

    best_params: dict[str, Any]
    best_score: float
    default_score: float
    num_boost_round: int
    oof_pred: np.ndarray
    oof_mask: np.ndarray
    trials_df: pd.DataFrame


def _log_trial(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
    logger.info(
        "trial %d %s score=%s best=%s",
        trial.number,
        trial.state.name,
        "n/a" if trial.value is None else f"{trial.value:.5f}",
        f"{study.best_value:.5f}" if any(t.value is not None for t in study.trials) else "n/a",
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)


def tune(
    name: str,
    X: pd.DataFrame,
    y: Any,
    dates: Iterable[Any] | pd.Series,
    task: str,
    cfg: Config,
    weight: Any = None,
) -> TuneResult:
    """Tune LightGBM for ``task`` with Optuna on expanding-window folds of the training years.

    The study is stored in ``models/optuna/{name}.db`` and resumes if it exists; trials already
    finished count toward ``tuning.n_trials``. Also scores :func:`default_params` on the same
    folds and writes ``models/{name}_best_params.json`` and ``models/{name}_trials.csv``.
    """
    _check_task(task)
    configure_threads(cfg)
    n_trials = int(cfg.get("tuning.n_trials"))
    timeout_s = float(cfg.get("tuning.timeout_minutes")) * 60.0
    seed = int(cfg.get("tuning.seed"))
    stop_rounds = int(cfg.get("tuning.early_stopping_rounds"))
    max_rounds = int(cfg.get("tuning.max_boost_rounds"))
    test_years = [int(v) for v in cfg.get("years.test")]
    folds = expanding_folds(
        dates, [int(v) for v in cfg.get("years.cv_validation_years")], test_years
    )
    years = _years(dates)

    def run_cv(params: dict[str, Any], trial: optuna.trial.BaseTrial | None = None):
        return cv_score(params, X, y, folds, task, stop_rounds, max_rounds, weight, trial)

    optuna_dir = cfg.models_dir / "optuna"
    optuna_dir.mkdir(parents=True, exist_ok=True)
    storage = optuna.storages.RDBStorage(f"sqlite:///{(optuna_dir / f'{name}.db').as_posix()}")
    try:
        done_states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
        study = optuna.create_study(
            study_name=name,
            storage=storage,
            load_if_exists=True,
            direction="maximize" if is_higher_better(task) else "minimize",
            sampler=optuna.samplers.TPESampler(seed=seed),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0),
        )
        n_done = sum(t.state in done_states for t in study.trials)
        higher = is_higher_better(task)
        session_best: dict[str, Any] = {"number": -1, "score": None, "oof": None}

        def objective(trial: optuna.Trial) -> float:
            params = _full_params(task, search_space(trial, task))
            trial.set_user_attr("params", params)
            score, iters, oof = run_cv(params, trial)
            trial.set_user_attr("best_iterations", iters)
            prev = session_best["score"]
            if prev is None or (score > prev if higher else score < prev):
                session_best.update(number=trial.number, score=score, oof=oof)
            return score

        remaining = n_trials - n_done
        if remaining > 0:
            # a different sampler seed per resume avoids replaying the same startup draws
            study.sampler = optuna.samplers.TPESampler(seed=seed + n_done)
            study.optimize(objective, n_trials=remaining, timeout=timeout_s, callbacks=[_log_trial])
        else:
            logger.info("study %s already has %d finished trials; reusing", name, n_done)

        best = study.best_trial
        best_params = dict(best.user_attrs["params"])
        iterations = list(best.user_attrs["best_iterations"])
        if best.number == session_best["number"]:
            oof = session_best["oof"]
        else:
            _, _, oof = run_cv(best_params)
        default_score = study.user_attrs.get("default_score")
        if default_score is None:
            default_score = run_cv(default_params(task))[0]
            study.set_user_attr("default_score", default_score)
        trials_df = study.trials_dataframe(
            attrs=(
                "number",
                "value",
                "state",
                "datetime_start",
                "datetime_complete",
                "duration",
                "params",
            )
        )
        n_finished = sum(t.state in done_states for t in study.trials)
    finally:
        storage.engine.dispose()

    num_boost_round = max(1, int(round(float(np.median(iterations)))))
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        cfg.models_dir / f"{name}_best_params.json",
        {
            "name": name,
            "task": task,
            "best_params": best_params,
            "best_cv_score": float(best.value),
            "default_cv_score": float(default_score),
            "median_best_iteration": num_boost_round,
            "n_trials": n_finished,
            "folds": [
                {
                    "validation_year": int(years[va[0]]),
                    "n_train": int(len(tr)),
                    "n_valid": int(len(va)),
                }
                for tr, va in folds
            ],
        },
    )
    trials_df.to_csv(cfg.models_dir / f"{name}_trials.csv", index=False, encoding="utf-8")
    return TuneResult(
        best_params=best_params,
        best_score=float(best.value),
        default_score=float(default_score),
        num_boost_round=num_boost_round,
        oof_pred=oof,
        oof_mask=~np.isnan(oof),
        trials_df=trials_df,
    )


def fit_final(
    X: pd.DataFrame,
    y: Any,
    params: dict[str, Any],
    num_boost_round: int,
    task: str,
    weight: Any = None,
    dates: Iterable[Any] | pd.Series | None = None,
    test_years: Sequence[int] = DEFAULT_TEST_YEARS,
) -> lgb.Booster:
    """Train on every row given (training years only) for ``num_boost_round``, no early stopping.

    If ``dates`` is given, raises ``ValueError`` when any date falls in ``test_years``.
    """
    _check_task(task)
    if dates is not None and np.isin(_years(dates), list(test_years)).any():
        raise ValueError(f"training data contains test-year rows ({sorted(test_years)})")
    full = _full_params(task, params)
    train_set = lgb.Dataset(
        X, np.asarray(y, dtype=float), weight=None if weight is None else np.asarray(weight)
    )
    return lgb.train(full, train_set, num_boost_round=int(num_boost_round))


def fit_calibrator(oof_pred: Any, y: Any) -> IsotonicRegression:
    """Isotonic calibrator fitted on the non-NaN out-of-fold predictions only."""
    p = np.asarray(oof_pred, dtype=float)
    t = np.asarray(y, dtype=float)
    keep = ~np.isnan(p)
    if not keep.any():
        raise ValueError("no out-of-fold predictions to calibrate on")
    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p[keep], t[keep] > 0)


@dataclass
class CalibratedClassifier:
    """A LightGBM booster plus an isotonic calibration curve."""

    booster: lgb.Booster
    calibrator: IsotonicRegression

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        """Uncalibrated probabilities from the booster."""
        return np.asarray(self.booster.predict(X), dtype=float)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated probabilities (monotone in the raw score)."""
        return np.asarray(self.calibrator.predict(self.predict_raw(X)), dtype=float)

    def save(self, path_prefix: str | Path) -> None:
        """Write ``{prefix}.txt`` (LightGBM text model) and ``{prefix}_calibration.json``."""
        prefix = str(path_prefix)
        Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(f"{prefix}.txt")
        _write_json(
            Path(f"{prefix}_calibration.json"),
            {
                "x": [float(v) for v in self.calibrator.X_thresholds_],
                "y": [float(v) for v in self.calibrator.y_thresholds_],
            },
        )

    @classmethod
    def load(cls, path_prefix: str | Path) -> CalibratedClassifier:
        """Load a classifier written by :meth:`save` (no pickle involved)."""
        prefix = str(path_prefix)
        booster = lgb.Booster(model_file=f"{prefix}.txt")
        with Path(f"{prefix}_calibration.json").open("r", encoding="utf-8") as fh:
            curve = json.load(fh)
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        calibrator.fit(np.asarray(curve["x"]), np.asarray(curve["y"]))
        return cls(booster, calibrator)
