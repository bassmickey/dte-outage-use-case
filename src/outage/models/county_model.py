"""County models M1 (outage-day classifier) and M2 (impact regressors) on REAL data.

Answers the client's question "is the weather forecast good enough?" by training the same model
design on four weather inputs (spec 6.2):

=================  ==============  ==============  ===========================================
Scenario           Train features  Test features   Meaning
=================  ==============  ==============  ===========================================
A_perfect          ``obs_``        ``obs_``        ceiling if the forecast were perfect
B_day_ahead        ``fc1_``        ``fc1_``        realistic skill ~24 h ahead (main)
C_two_day          ``fc2_``        ``fc2_``        decay with lead time
D_mismatch         ``obs_`` base   ``fc1_`` base   model trained on observations fed forecasts
=================  ==============  ==============  ===========================================

Every scenario uses the SAME county-days (rows with observed, day-ahead and two-day-ahead
weather), so differences come from the weather input alone. Training years exclude years whose
EAGLE-I coverage is below ``eaglei.coverage_min``. Tuning, early stopping and calibration use
only the training years (expanding-window CV in :mod:`outage.models.tuning`); 2024–2025 is
scored once at the end.

Headline: ``skill_retained = (B − baseline) / (A − baseline)`` on PR-AUC (and Brier), with the
climatology baseline (same county, same month outage-day rate in training).

Outputs:
* ``models/county_metrics.json`` – all scenarios, baselines, skill retained, M2, top SHAP.
* ``models/m1_<scenario>.txt`` + ``_calibration.json``; ``models/m2_<target>_<scenario>.txt``.
* ``data/processed/county_predictions.parquet`` – county_fips, date, scenario, split,
  p_outage, customer_hours_pred, singles_pred, driver_1..3. Scenarios A and B cover every year:
  training years are cross-fitted leave-one-year-out (so the M1/M2 values fed to the circuit
  models are out-of-sample everywhere); C and D cover the test years.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd

from outage.config import Config
from outage.contracts import read_table, write_table
from outage.features import county_features as cf
from outage.models import evaluate, explain, tuning

log = logging.getLogger(__name__)

SCENARIOS: dict[str, tuple[str, str]] = {
    "A_perfect": ("obs", "obs"),
    "B_day_ahead": ("fc1", "fc1"),
    "C_two_day": ("fc2", "fc2"),
    "D_mismatch": ("obs", "fc1"),
}
LOYO_SCENARIOS = ("A_perfect", "B_day_ahead")
M2_TARGETS: dict[str, str] = {"customer_hours": "tweedie", "singles_proxy": "poisson"}
M2_SCENARIOS = ("A_perfect", "B_day_ahead", "C_two_day")
N_DRIVERS = 3


# ----------------------------------------------------------------------------- data


def load_features(cfg: Config) -> pd.DataFrame:
    """County-day features restricted to rows usable by every scenario."""
    path = cfg.processed / cf.OUT_FEATURES
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run `python -m outage train-county`")
    df = read_table(path, "county_day")
    df = df[df["has_obs"].astype(bool) & df["has_fc1"].astype(bool) & df["has_fc2"].astype(bool)]
    df = df.assign(year=df["date"].dt.year, month=df["date"].dt.month)
    return df.reset_index(drop=True)


def split_rows(df: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, list[int]]:
    """Training rows (good-coverage training years) and test rows; also the excluded years."""
    train_years = [int(y) for y in cfg.get("years.train")]
    test_years = [int(y) for y in cfg.get("years.test")]
    cov_min = float(cfg.get("eaglei.coverage_min"))
    by_year = df.groupby("year")["coverage"].first()
    excluded = sorted(int(y) for y, c in by_year.items() if pd.notna(c) and c < cov_min)
    keep = [y for y in train_years if y not in excluded]
    train = df[df["year"].isin(keep)].reset_index(drop=True)
    test = df[df["year"].isin(test_years)].reset_index(drop=True)
    return train, test, excluded


def scenario_matrix(df: pd.DataFrame, scenario: str, side: str) -> pd.DataFrame:
    """Feature matrix for ``scenario`` on the ``train`` or ``test`` side."""
    train_v, test_v = SCENARIOS[scenario]
    version = train_v if side == "train" else test_v
    if scenario == "D_mismatch":
        return cf.as_base(df, version)[cf.base_feature_columns()]
    return df[cf.feature_columns(version)]


# ----------------------------------------------------------------------------- fitting


def fit_classifier(
    name: str, X: pd.DataFrame, y: np.ndarray, dates: pd.Series, cfg: Config
) -> tuple[tuning.CalibratedClassifier, tuning.TuneResult, tuning.CalibratedClassifier]:
    """Tune, fit and calibrate a binary model; also a default-parameter model for comparison."""
    result = tuning.tune(name, X, y, dates, "binary", cfg)
    test_years = [int(v) for v in cfg.get("years.test")]
    booster = tuning.fit_final(
        X,
        y,
        result.best_params,
        result.num_boost_round,
        "binary",
        dates=dates,
        test_years=test_years,
    )
    tuned = tuning.CalibratedClassifier(booster, tuning.fit_calibrator(result.oof_pred, y))
    default = _default_model(X, y, dates, "binary", cfg)
    return tuned, result, default


def _default_model(X, y, dates, task: str, cfg: Config):
    """Default LightGBM parameters, rounds from the same CV folds (and calibrated if binary)."""
    folds = tuning.expanding_folds(
        dates,
        [int(v) for v in cfg.get("years.cv_validation_years")],
        [int(v) for v in cfg.get("years.test")],
    )
    params = tuning.default_params(task)
    _, iters, oof = tuning.cv_score(
        params,
        X,
        y,
        folds,
        task,
        int(cfg.get("tuning.early_stopping_rounds")),
        int(cfg.get("tuning.max_boost_rounds")),
    )
    booster = tuning.fit_final(X, y, params, int(np.median(iters)), task)
    if task == "binary":
        return tuning.CalibratedClassifier(booster, tuning.fit_calibrator(oof, y))
    return booster


def loyo_predict(
    X: pd.DataFrame,
    y: np.ndarray,
    years: pd.Series,
    params: dict[str, Any],
    rounds: int,
    task: str,
    calibrator: Any = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Leave-one-year-out predictions (and SHAP) for every training row.

    Each training year is predicted by a model fitted on the other training years, so the
    values are out-of-sample. Binary outputs go through ``calibrator`` when given.
    """
    pred = np.full(len(X), np.nan)
    contrib = pd.DataFrame(np.nan, index=X.index, columns=X.columns)
    for year in sorted(years.unique()):
        held = (years == year).to_numpy()
        booster = tuning.fit_final(X[~held], y[~held], params, rounds, task)
        raw = booster.predict(X[held])
        pred[held] = calibrator.predict(raw) if calibrator is not None else raw
        contrib.loc[held] = explain.shap_values(booster, X[held]).to_numpy()
    return pred, contrib


# ----------------------------------------------------------------------------- metrics


def binary_block(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    """Classification metrics plus reliability bins (JSON-ready)."""
    return evaluate.to_jsonable(evaluate.summarize_binary(y, p))


def baselines(train: pd.DataFrame, test: pd.DataFrame, target: str) -> dict[str, np.ndarray]:
    """Climatology (same county, same month in training) and persistence (yesterday) baselines."""
    clim = evaluate.climatology_baseline(train, test, ["county_fips", "month"], target)
    pers = evaluate.persistence_baseline(test, target, "county_fips")
    return {"climatology": clim, "persistence": pers}


def skill_block(m1: dict[str, Any]) -> dict[str, Any]:
    """Skill retained by the day-ahead model relative to the perfect-forecast ceiling."""
    a, b = m1["A_perfect"], m1["B_day_ahead"]
    base = m1["baselines"]["climatology"]
    return {
        "baseline": "climatology",
        "pr_auc": evaluate.skill_retained(b["pr_auc"], a["pr_auc"], base["pr_auc"]),
        "brier": evaluate.skill_retained(b["brier"], a["brier"], base["brier"], False),
        "two_day_pr_auc": evaluate.skill_retained(
            m1["C_two_day"]["pr_auc"], a["pr_auc"], base["pr_auc"]
        ),
    }


def _drivers(contrib: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    return explain.driver_frame(contrib, X, k=N_DRIVERS).reset_index(drop=True)


# ----------------------------------------------------------------------------- run


def run(cfg: Config) -> dict[str, Any]:
    """Train M1 for scenarios A–D and M2 for A–C; write metrics, models and predictions."""
    df = load_features(cfg)
    train, test, excluded = split_rows(df, cfg)
    if train.empty or test.empty:
        raise ValueError("no training or test rows after filtering; check years and inputs")
    log.info(
        "county model: %d train rows, %d test rows, excluded years %s",
        len(train),
        len(test),
        excluded,
    )
    models_dir = cfg.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    y_tr = train["y_outage_day"].to_numpy(dtype=float)
    y_te = test["y_outage_day"].to_numpy(dtype=float)
    keys_te = test[["county_fips", "date"]]

    m1: dict[str, Any] = {}
    pred_frames: list[pd.DataFrame] = []
    shap_top: dict[str, Any] = {}
    for scenario in SCENARIOS:
        X_tr = scenario_matrix(train, scenario, "train")
        X_te = scenario_matrix(test, scenario, "test")
        model, result, default = fit_classifier(f"m1_{scenario}", X_tr, y_tr, train["date"], cfg)
        model.save(models_dir / f"m1_{scenario}")
        p_te = model.predict(X_te)
        block = binary_block(y_te, p_te)
        block.update(
            tuned_pr_auc=block["pr_auc"],
            default_pr_auc=evaluate.classification_metrics(y_te, default.predict(X_te))["pr_auc"],
            cv_best=result.best_score,
            cv_default=result.default_score,
            num_boost_round=result.num_boost_round,
            n_features=X_tr.shape[1],
        )
        m1[scenario] = evaluate.to_jsonable(block)
        contrib_te = explain.shap_values(model.booster, X_te)
        shap_top[scenario] = evaluate.to_jsonable(
            explain.mean_abs_shap(contrib_te).head(20).to_dict(orient="records")
        )
        frame = keys_te.assign(scenario=scenario, split="test", p_outage=p_te)
        frame = pd.concat([frame, _drivers(contrib_te, X_te)], axis=1)
        if scenario in LOYO_SCENARIOS:
            p_tr, contrib_tr = loyo_predict(
                X_tr,
                y_tr,
                train["year"],
                result.best_params,
                result.num_boost_round,
                "binary",
                model.calibrator,
            )
            loyo = train[["county_fips", "date"]].assign(
                scenario=scenario, split="train_loyo", p_outage=p_tr
            )
            frame = pd.concat(
                [pd.concat([loyo, _drivers(contrib_tr, X_tr)], axis=1), frame],
                ignore_index=True,
            )
        pred_frames.append(frame)
        log.info("M1 %s test PR-AUC %.3f", scenario, m1[scenario]["pr_auc"])

    m1["baselines"] = {
        name: binary_block(y_te, np.clip(p, 0, 1))
        for name, p in baselines(train, test, "y_outage_day").items()
    }
    skill = skill_block(m1)

    predictions = pd.concat(pred_frames, ignore_index=True)
    m2, m2_preds = train_m2(train, test, cfg)
    predictions = predictions.merge(
        m2_preds, on=["county_fips", "date", "scenario", "split"], how="left"
    )
    predictions["county_fips"] = predictions["county_fips"].astype(str)
    write_table(predictions, cfg.processed / "county_predictions.parquet")

    metrics = {
        "rows": {"train": len(train), "test": len(test)},
        "train_years": sorted(int(y) for y in train["year"].unique()),
        "test_years": sorted(int(y) for y in test["year"].unique()),
        "excluded_years_low_coverage": excluded,
        "m1": m1,
        "skill_retained": skill,
        "m2": m2,
        "shap_top": shap_top,
        "notes": (
            "Real EAGLE-I and NOAA data. Same county-days for every scenario. "
            "Baseline for skill retained: climatology (county x month)."
        ),
    }
    with (models_dir / "county_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(evaluate.to_jsonable(metrics), fh, indent=2)
    log.info("skill retained (PR-AUC): %.3f", skill["pr_auc"])
    return {"skill_retained_pr_auc": skill["pr_auc"], "m1_pr_auc_B": m1["B_day_ahead"]["pr_auc"]}


def train_m2(
    train: pd.DataFrame, test: pd.DataFrame, cfg: Config
) -> tuple[dict[str, Any], pd.DataFrame]:
    """M2 impact models (customer-hours Tweedie, singles-proxy Poisson) for scenarios A–C."""
    out: dict[str, Any] = {}
    frames: dict[tuple[str, str], pd.DataFrame] = {}
    pred_col = {"customer_hours": "customer_hours_pred", "singles_proxy": "singles_pred"}
    for target, task in M2_TARGETS.items():
        y_tr = train[target].to_numpy(dtype=float)
        y_te = test[target].to_numpy(dtype=float)
        kind = "tweedie" if task == "tweedie" else "poisson"
        block: dict[str, Any] = {}
        for scenario in M2_SCENARIOS:
            X_tr = scenario_matrix(train, scenario, "train")
            X_te = scenario_matrix(test, scenario, "test")
            result = tuning.tune(f"m2_{target}_{scenario}", X_tr, y_tr, train["date"], task, cfg)
            booster = tuning.fit_final(
                X_tr,
                y_tr,
                result.best_params,
                result.num_boost_round,
                task,
                dates=train["date"],
                test_years=[int(v) for v in cfg.get("years.test")],
            )
            booster.save_model(str(cfg.models_dir / f"m2_{target}_{scenario}.txt"))
            power = tuning.SCORING_TWEEDIE_POWER  # same scale for tuned, default and baseline
            pred = booster.predict(X_te)
            default = _default_model(X_tr, y_tr, train["date"], task, cfg)
            metrics = evaluate.regression_metrics(y_te, pred, kind, power)
            metrics["default"] = evaluate.regression_metrics(
                y_te, default.predict(X_te), kind, power
            )
            metrics.update(cv_best=result.best_score, cv_default=result.default_score)
            block[scenario] = evaluate.to_jsonable(metrics)
            test_frame = test[["county_fips", "date"]].assign(
                scenario=scenario, split="test", **{pred_col[target]: pred}
            )
            parts = [test_frame]
            if scenario in LOYO_SCENARIOS:
                p_tr, _ = loyo_predict(
                    X_tr, y_tr, train["year"], result.best_params, result.num_boost_round, task
                )
                parts.insert(
                    0,
                    train[["county_fips", "date"]].assign(
                        scenario=scenario, split="train_loyo", **{pred_col[target]: p_tr}
                    ),
                )
            frame = pd.concat(parts, ignore_index=True)
            key = (target, scenario)
            frames[key] = frame
        clim = evaluate.climatology_baseline(train, test, ["county_fips", "month"], target)
        block["climatology"] = evaluate.to_jsonable(evaluate.regression_metrics(y_te, clim, kind))
        out[target] = block
    merged = None
    for scenario in M2_SCENARIOS:
        part = frames[("customer_hours", scenario)].merge(
            frames[("singles_proxy", scenario)], on=["county_fips", "date", "scenario", "split"]
        )
        merged = part if merged is None else pd.concat([merged, part], ignore_index=True)
    return out, merged
