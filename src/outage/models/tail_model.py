"""M3: storm tail model on REAL data.

Predicts the cleanup tail of a county outage event (hours from when customers out falls below
10% of the peak until the event ends, see :mod:`outage.targets.events`). The tail is where
most singles live, so it tells crews how long the clean-up will last.

The prediction is made once the peak has passed, so the peak size and the time from start to
peak are known. Features: peak customers out (count and share of county customers), hours from
start to peak, the observed weather of the start day (``w_`` base columns), antecedent rain,
season, static county attributes and outage history. Event customer-hours and end time are
never used (they include the tail).

Training events start in good-coverage training years; test events start in 2024–2025.
Tuning uses the MAE objective (spec 6.3). Baselines: the training median tail of the same
county and the overall training median.

Outputs: ``models/m3_tail.txt``, ``models/tail_metrics.json`` (also copied into
``county_metrics.json`` under ``m3`` when that file exists) and
``data/processed/tail_predictions.parquet``.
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

EVENT_FEATURES = ("peak_customers_out", "peak_share", "hours_to_peak")
WEATHER_VERSION = "obs"


def feature_columns() -> list[str]:
    """M3 model features."""
    return [*EVENT_FEATURES, *cf.base_feature_columns()]


def build_event_table(events: pd.DataFrame, features: pd.DataFrame, tz: str) -> pd.DataFrame:
    """Join each event to the county-day features of its local start date."""
    ev = events.copy()
    ev["date"] = ev["start_ts"].dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()
    ev["hours_to_peak"] = (ev["peak_ts"] - ev["start_ts"]).dt.total_seconds() / 3600.0
    day = cf.as_base(features, WEATHER_VERSION)
    keep = [*cf.KEY_COLUMNS, *cf.base_feature_columns(), "coverage"]
    day = day[day["has_obs"].astype(bool)][keep]
    table = ev.merge(day, on=["county_fips", "date"], how="inner")
    table["peak_share"] = table["peak_customers_out"] / table["customers"].where(
        table["customers"] > 0
    )
    table["year"] = table["date"].dt.year
    return table.reset_index(drop=True)


def split_events(table: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training events (good-coverage training years) and test events."""
    train_years = [int(y) for y in cfg.get("years.train")]
    test_years = [int(y) for y in cfg.get("years.test")]
    cov_min = float(cfg.get("eaglei.coverage_min"))
    low = table["coverage"].notna() & (table["coverage"] < cov_min)
    train = table[table["year"].isin(train_years) & ~low].reset_index(drop=True)
    test = table[table["year"].isin(test_years)].reset_index(drop=True)
    return train, test


def median_baselines(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Same-county training median tail (overall median for unseen counties) and overall median."""
    overall = float(train["tail_hours"].median())
    by_county = train.groupby("county_fips")["tail_hours"].median()
    county = test["county_fips"].map(by_county).fillna(overall).to_numpy(dtype=float)
    return {"county_median": county, "overall_median": np.full(len(test), overall)}


def run(cfg: Config) -> dict[str, Any]:
    """Tune and fit M3, score the test events, write metrics and predictions."""
    feat_path = cfg.processed / cf.OUT_FEATURES
    events_path = cfg.processed / "events.parquet"
    for path in (feat_path, events_path):
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run build-targets and train-county")
    events = read_table(events_path, "events")
    features = read_table(feat_path, "county_day")
    table = build_event_table(events, features, cfg.tz)
    train, test = split_events(table, cfg)
    if train.empty or test.empty:
        raise ValueError("no training or test events after filtering")
    cols = feature_columns()
    X_tr, X_te = train[cols], test[cols]
    y_tr = train["tail_hours"].to_numpy(dtype=float)
    y_te = test["tail_hours"].to_numpy(dtype=float)

    result = tuning.tune("m3_tail", X_tr, y_tr, train["date"], "mae", cfg)
    test_years = [int(v) for v in cfg.get("years.test")]
    booster = tuning.fit_final(
        X_tr,
        y_tr,
        result.best_params,
        result.num_boost_round,
        "mae",
        dates=train["date"],
        test_years=test_years,
    )
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(cfg.models_dir / "m3_tail.txt"))
    pred = np.clip(booster.predict(X_te), 0.0, None)

    default_params = tuning.default_params("mae")
    folds = tuning.expanding_folds(
        train["date"], [int(v) for v in cfg.get("years.cv_validation_years")], test_years
    )
    _, iters, _ = tuning.cv_score(
        default_params,
        X_tr,
        y_tr,
        folds,
        "mae",
        int(cfg.get("tuning.early_stopping_rounds")),
        int(cfg.get("tuning.max_boost_rounds")),
    )
    default = tuning.fit_final(X_tr, y_tr, default_params, int(np.median(iters)), "mae")

    metrics: dict[str, Any] = {
        "rows": {"train": len(train), "test": len(test)},
        "tuned": evaluate.regression_metrics(y_te, pred, "mae"),
        "default": evaluate.regression_metrics(
            y_te, np.clip(default.predict(X_te), 0.0, None), "mae"
        ),
        "baselines": {
            name: evaluate.regression_metrics(y_te, values, "mae")
            for name, values in median_baselines(train, test).items()
        },
        "cv_best": result.best_score,
        "cv_default": result.default_score,
        "num_boost_round": result.num_boost_round,
        "test_tail_hours_median": float(np.median(y_te)),
        "shap_top": explain.mean_abs_shap(explain.shap_values(booster, X_te))
        .head(15)
        .to_dict(orient="records"),
    }
    metrics = evaluate.to_jsonable(metrics)
    with (cfg.models_dir / "tail_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    county_metrics = cfg.models_dir / "county_metrics.json"
    if county_metrics.is_file():
        with county_metrics.open("r", encoding="utf-8") as fh:
            merged = json.load(fh)
        merged["m3"] = metrics
        with county_metrics.open("w", encoding="utf-8") as fh:
            json.dump(merged, fh, indent=2)

    out = test[["event_id", "county_fips", "start_ts", "peak_customers_out", "tail_hours"]].assign(
        tail_pred=pred
    )
    write_table(out, cfg.processed / "tail_predictions.parquet")
    log.info(
        "M3 tail MAE %.2f h (county median baseline %.2f h)",
        metrics["tuned"]["mae"],
        metrics["baselines"]["county_median"]["mae"],
    )
    return {"m3_mae": metrics["tuned"]["mae"], "test_events": len(test)}
