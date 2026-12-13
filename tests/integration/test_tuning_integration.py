"""Integration test: tune (2 trials), final fit, calibration and prediction end to end."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from outage.config import Config
from outage.models import tuning

pytestmark = pytest.mark.integration


def test_binary_tune_fit_final_calibrate_predict(cfg: Config) -> None:
    # Arrange
    rng = np.random.default_rng(7)
    dates = pd.Series(pd.date_range("2019-01-01", "2025-12-31", freq="D"))
    X = pd.DataFrame(rng.normal(size=(len(dates), 5)), columns=list("abcde"))
    logit = 1.8 * X["a"] - 1.2 * X["b"] - 2.0
    y = pd.Series((rng.random(len(X)) < 1 / (1 + np.exp(-logit))).astype(int))
    train = (dates.dt.year <= 2023).to_numpy()
    test = ~train
    # Act
    result = tuning.tune("m1_integration", X, y, dates, "binary", cfg)
    booster = tuning.fit_final(
        X[train],
        y[train],
        result.best_params,
        result.num_boost_round,
        "binary",
        dates=dates[train],
    )
    calibrator = tuning.fit_calibrator(result.oof_pred, y)
    model = tuning.CalibratedClassifier(booster, calibrator)
    model.save(cfg.models_dir / "m1_integration")
    reloaded = tuning.CalibratedClassifier.load(cfg.models_dir / "m1_integration")
    proba = reloaded.predict(X[test])
    # Assert
    assert len(result.trials_df) == cfg.get("tuning.n_trials") == 2
    assert result.oof_mask.sum() > 0
    assert not dates[result.oof_mask].dt.year.isin(cfg.get("years.test")).any()
    payload = json.loads((cfg.models_dir / "m1_integration_best_params.json").read_text("utf-8"))
    assert payload["best_cv_score"] == pytest.approx(result.best_score)
    assert booster.num_trees() == result.num_boost_round
    assert proba.shape == (test.sum(),)
    assert np.all((proba >= 0) & (proba <= 1))
    assert np.array_equal(proba, model.predict(X[test]))
    assert tuning.metric("binary", y[test], proba) > y[test].mean()
