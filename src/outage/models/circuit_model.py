"""Circuit models M4 (no AMI), M5 (with AMI) and M5 at 50% AMI coverage.

SYNTHETIC LAYER: circuits, singles and AMI signals are generated, so the AMI uplift measured here
is built into the generator and is illustrative only. County weather and the county model
outputs it stacks are real.

Leakage rules (see ``outage.features.circuit_features`` for the features themselves):

* Training rows are the ``years.train`` years; the test years (``years.test``, 2024-2025) are
  never used for tuning, early stopping, calibration or choosing the number of rounds.
* ``health``, ``incipient_active``, ``incipient_at_single`` and ``detectable`` are hidden truth
  and are never in a feature list (:data:`outage.features.circuit_features.HIDDEN_COLUMNS`).
* The county model outputs ``m1_prob``/``m2_customer_hours`` are out-of-sample in every year.

Procedure (same budgets and search space for M4 and M5, so the comparison is fair):

1. Tuning sample. Optuna tuning on about 2M training rows is slow, so ``tuning.tune`` runs on a
   deterministic sample: every positive row plus a fixed-seed share ``circuit_model.neg_rate``
   (default 0.2) of the negative rows. Sampled negatives carry sample weight ``1 / neg_rate`` so
   the weighted class balance matches the full data. M4 and M5 use the SAME sampled rows.
   Validation scores inside tuning are unweighted (PR-AUC on the sampled folds).
2. Rounds and calibration on the full training years. With the best parameters,
   ``tuning.cv_score`` is run once on ALL training rows (same expanding folds, early stopping).
   Its out-of-fold predictions fit the isotonic calibrator and the median best iteration is the
   number of boosting rounds of the final model, which ``tuning.fit_final`` trains on all
   training rows. Calibration never sees test rows.
3. ``M5_cov50`` reuses the M5 parameters with AMI features masked to NaN for circuits outside a
   50% random coverage (``mask_ami``) in both train and test, then refits and recalibrates.
4. Every model is also fit with ``tuning.default_params`` (rounds from cv_score on the same
   folds) to report tuned vs default test PR-AUC.

Test metrics rank by the raw booster score (isotonic calibration only adds ties), while Brier and
the reliability table use the calibrated risk. Capture rates are the share of next-day singles
(overall, and singles hidden behind a multiple-outage event) on the top 1%, 5% and 10% circuits
of each day.

Drivers (top-3 SHAP phrases) are computed only for each day's ``circuit_model.driver_top_n``
(default 50) highest-risk circuits to bound runtime; other circuit-days get empty strings.
Optional config keys (defaults in brackets): ``circuit_model.neg_rate`` [0.2],
``circuit_model.shap_sample`` [50000], ``circuit_model.driver_top_n`` [50].
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from outage.config import Config
from outage.contracts import write_table
from outage.features.circuit_features import (
    M4_FEATURES,
    M5_FEATURES,
    OUT_FILE,
    mask_ami,
)
from outage.models import evaluate, explain, tuning

logger = logging.getLogger(__name__)

MODELS = ("M4", "M5", "M5_cov50")
COVERAGE = 0.5
TOP_FEATURES = 20
PREDICTIONS_FILE = "circuit_predictions.parquet"
METRICS_FILE = "circuit_metrics.json"
NOTES = "synthetic circuit layer; AMI uplift is built into the generator"


def tuning_sample(y: np.ndarray, neg_rate: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Row positions of all positives plus a ``neg_rate`` share of negatives, with weights.

    Sampled negatives get weight ``1 / neg_rate``; positives get 1. Deterministic for a seed.
    """
    if not 0.0 < neg_rate <= 1.0:
        raise ValueError(f"neg_rate must be in (0, 1], got {neg_rate}")
    positive = np.asarray(y) > 0
    keep = positive | (np.random.default_rng(seed).random(len(positive)) < neg_rate)
    idx = np.flatnonzero(keep)
    weight = np.where(positive[idx], 1.0, 1.0 / neg_rate)
    return idx, weight


def _fit_on_full(
    params: dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    dates: pd.Series,
    cfg: Config,
    calibrate: bool,
) -> tuple[lgb.Booster, Any, float, int]:
    """cv_score on all training rows, then fit_final; returns booster, calibrator, cv, rounds."""
    folds = tuning.expanding_folds(
        dates,
        [int(v) for v in cfg.get("years.cv_validation_years")],
        [int(v) for v in cfg.get("years.test")],
    )
    score, iterations, oof = tuning.cv_score(
        params,
        X,
        y,
        folds,
        "binary",
        int(cfg.get("tuning.early_stopping_rounds")),
        int(cfg.get("tuning.max_boost_rounds")),
    )
    rounds = max(1, round(float(np.median(iterations))))
    booster = tuning.fit_final(
        X,
        y,
        params,
        rounds,
        "binary",
        dates=dates,
        test_years=[int(v) for v in cfg.get("years.test")],
    )
    calibrator = tuning.fit_calibrator(oof, y) if calibrate else None
    return booster, calibrator, score, rounds


def _importance(booster: lgb.Booster, X: pd.DataFrame) -> list[dict[str, Any]]:
    table = explain.mean_abs_shap(explain.shap_values(booster, X)).head(TOP_FEATURES)
    return table.to_dict(orient="records")


def _driver_columns(
    booster: lgb.Booster, X: pd.DataFrame, dates: pd.Series, raw: np.ndarray, top_n: int
) -> dict[str, np.ndarray]:
    """SHAP driver phrases for each day's ``top_n`` highest-scoring rows; "" elsewhere."""
    rank = pd.Series(raw).groupby(dates.to_numpy()).rank(method="first", ascending=False)
    chosen = np.flatnonzero(rank.to_numpy() <= top_n)
    columns = {f"driver_{i}": np.full(len(X), "", dtype=object) for i in (1, 2, 3)}
    if len(chosen):
        sub = X.iloc[chosen]
        phrases = explain.driver_frame(explain.shap_values(booster, sub), sub)
        for name in columns:
            columns[name][chosen] = phrases[name].to_numpy(dtype=object)
    return columns


def _evaluate(
    name: str,
    model: tuning.CalibratedClassifier,
    default_booster: lgb.Booster,
    X_test: pd.DataFrame,
    test: pd.DataFrame,
    shap_rows: np.ndarray,
    top_n: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Test-period metrics and the prediction table (risk plus drivers) for one model."""
    y = test["y_single"].to_numpy()
    raw = model.predict_raw(X_test)
    risk = np.asarray(model.calibrator.predict(raw), dtype=float)
    default_raw = np.asarray(default_booster.predict(X_test), dtype=float)
    ranked = evaluate.classification_metrics(y, raw)
    calibrated = evaluate.classification_metrics(y, risk)
    ranking = pd.DataFrame(
        {
            "date": test["date"].to_numpy(),
            "score": raw,
            "n_singles": test["n_singles"].to_numpy(dtype=float),
            "n_hidden_singles": test["n_hidden_singles"].to_numpy(dtype=float),
        }
    )
    metrics = {
        "pr_auc": ranked["pr_auc"],
        "roc_auc": ranked["roc_auc"],
        "pr_auc_calibrated": calibrated["pr_auc"],
        "brier": calibrated["brier"],
        "base_rate": calibrated["base_rate"],
        "n_test_rows": calibrated["n"],
        "capture": evaluate.capture_at_top_k(ranking, "score", "n_singles"),
        "capture_hidden": evaluate.capture_at_top_k(ranking, "score", "n_hidden_singles"),
        "reliability": evaluate.reliability_bins(y, risk),
        "tuned_pr_auc": ranked["pr_auc"],
        "default_pr_auc": evaluate.classification_metrics(y, default_raw)["pr_auc"],
        "top_features": _importance(model.booster, X_test.iloc[shap_rows]),
    }
    drivers = _driver_columns(model.booster, X_test, test["date"], raw, top_n)
    predictions = pd.DataFrame(
        {
            "circuit_id": test["circuit_id"].astype(str).to_numpy(),
            "date": test["date"].to_numpy(),
            "model": pd.Categorical([name] * len(test), categories=list(MODELS)),
            "risk": risk.astype(np.float32),
            **drivers,
        }
    )
    return metrics, predictions


def run(cfg: Config) -> dict[str, Any]:
    """Tune, fit, calibrate and evaluate M4, M5 and M5_cov50; write models, metrics, predictions."""
    started = time.perf_counter()
    tuning.configure_threads(cfg)
    day_path = cfg.processed / OUT_FILE
    circuits_path = cfg.processed / "circuits.parquet"
    for path, step in ((day_path, "train-circuit"), (circuits_path, "synth")):
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run `python -m outage {step}` first")
    day = pd.read_parquet(day_path)
    circuits = pd.read_parquet(circuits_path, columns=["circuit_id", "has_ami"])

    year = day["date"].dt.year.to_numpy()
    train_years = [int(v) for v in cfg.get("years.train")]
    test_years = [int(v) for v in cfg.get("years.test")]
    train = day.loc[np.isin(year, train_years)].reset_index(drop=True)
    test = day.loc[np.isin(year, test_years)].reset_index(drop=True)
    del day
    if train.empty or test.empty:
        raise ValueError("circuit_day has no training rows or no test rows")
    y_train = train["y_single"].to_numpy()
    logger.info(
        "circuit models: %d train rows (%.2f%% positive), %d test rows",
        len(train),
        100 * y_train.mean(),
        len(test),
    )

    neg_rate = float(cfg.get("circuit_model.neg_rate", 0.2))
    sample_idx, sample_weight = tuning_sample(y_train, neg_rate, int(cfg.get("tuning.seed")))
    logger.info(
        "tuning sample: %d of %d rows (neg_rate=%.2f)", len(sample_idx), len(train), neg_rate
    )
    shap_n = min(int(cfg.get("circuit_model.shap_sample", 50_000)), len(test))
    shap_rows = np.sort(np.random.default_rng(0).choice(len(test), size=shap_n, replace=False))
    top_n = int(cfg.get("circuit_model.driver_top_n", 50))
    seed = int(cfg.syn("seed"))

    metrics: dict[str, Any] = {}
    frames: list[pd.DataFrame] = []
    m5_params: dict[str, Any] = {}
    for name in MODELS:
        features = M4_FEATURES if name == "M4" else M5_FEATURES
        train_in, test_in = train, test
        if name == "M5_cov50":
            train_in = mask_ami(train, circuits, COVERAGE, seed)
            test_in = mask_ami(test, circuits, COVERAGE, seed)
        X_train, X_test = train_in[features], test_in[features]
        tag = name.lower()
        extra: dict[str, Any] = {}
        if name == "M5_cov50":
            params, params_file = m5_params, "m5_best_params.json"
        else:
            logger.info("%s: tuning on the sample", name)
            result = tuning.tune(
                tag,
                X_train.iloc[sample_idx],
                y_train[sample_idx],
                train["date"].iloc[sample_idx],
                "binary",
                cfg,
                weight=sample_weight,
            )
            params, params_file = result.best_params, f"{tag}_best_params.json"
            extra = {"tune_best_cv": result.best_score, "tune_default_cv": result.default_score}
            if name == "M5":
                m5_params = params
        logger.info("%s: cv + final fit + calibration on all training rows", name)
        booster, calibrator, cv_score, rounds = _fit_on_full(
            params, X_train, y_train, train["date"], cfg, calibrate=True
        )
        model = tuning.CalibratedClassifier(booster, calibrator)
        model.save(cfg.models_dir / tag)
        logger.info("%s: default-parameter fit", name)
        default_booster, _, default_cv, default_rounds = _fit_on_full(
            tuning.default_params("binary"), X_train, y_train, train["date"], cfg, calibrate=False
        )
        logger.info("%s: evaluating on the test period", name)
        model_metrics, predictions = _evaluate(
            name, model, default_booster, X_test, test_in, shap_rows, top_n
        )
        metrics[name] = {
            **model_metrics,
            **extra,
            "best_params_file": params_file,
            "num_boost_round": rounds,
            "default_num_boost_round": default_rounds,
            "cv_pr_auc_full": cv_score,
            "default_cv_pr_auc_full": default_cv,
            "n_features": len(features),
        }
        frames.append(predictions)
        logger.info(
            "%s: test PR-AUC %.4f (default %.4f), top-5%% capture %.3f",
            name,
            model_metrics["pr_auc"],
            model_metrics["default_pr_auc"],
            model_metrics["capture"]["top_5pct"],
        )

    payload = {
        "models": metrics,
        "ami_uplift": {
            "pr_auc_delta": metrics["M5"]["pr_auc"] - metrics["M4"]["pr_auc"],
            "capture_top_5pct_delta": (
                metrics["M5"]["capture"]["top_5pct"] - metrics["M4"]["capture"]["top_5pct"]
            ),
        },
        "notes": NOTES,
    }
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = cfg.models_dir / METRICS_FILE
    with Path(metrics_path).open("w", encoding="utf-8") as fh:
        json.dump(evaluate.to_jsonable(payload), fh, indent=2)
    predictions_path = write_table(
        pd.concat(frames, ignore_index=True), cfg.processed / PREDICTIONS_FILE
    )
    summary = {
        "metrics_path": str(metrics_path),
        "predictions_path": str(predictions_path),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "pr_auc": {name: metrics[name]["pr_auc"] for name in MODELS},
        "ami_uplift": payload["ami_uplift"],
        "seconds": round(time.perf_counter() - started, 1),
    }
    logger.info("circuit models done in %.0f s", summary["seconds"])
    return summary
