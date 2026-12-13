"""Integration test: M1/M2 (scenarios A–D) and M3 trained on a tiny fake county world."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from outage.contracts import write_table
from outage.features import county_features as cf
from outage.models import county_model, tail_model

pytestmark = pytest.mark.integration


def test_train_county_models_end_to_end(cfg, county_features_df, make_events_fn) -> None:
    # Arrange
    write_table(county_features_df, cfg.processed / cf.OUT_FEATURES, "county_day")
    write_table(make_events_fn(county_features_df), cfg.processed / "events.parquet", "events")
    # Act
    summary = county_model.run(cfg)
    tail_summary = tail_model.run(cfg)
    # Assert
    metrics = json.loads((cfg.models_dir / "county_metrics.json").read_text("utf-8"))
    assert set(county_model.SCENARIOS) <= set(metrics["m1"])
    assert set(metrics["m1"]["baselines"]) == {"climatology", "persistence"}
    assert metrics["excluded_years_low_coverage"] == [2019]
    assert "pr_auc" in metrics["skill_retained"]
    assert summary["m1_pr_auc_B"] == metrics["m1"]["B_day_ahead"]["pr_auc"]
    assert set(metrics["m2"]) == {"customer_hours", "singles_proxy"}
    assert "tweedie_deviance" in metrics["m2"]["customer_hours"]["B_day_ahead"]
    assert "m3" in metrics and tail_summary["test_events"] == metrics["m3"]["rows"]["test"]
    preds = pd.read_parquet(cfg.processed / "county_predictions.parquet")
    b = preds[preds["scenario"] == "B_day_ahead"]
    assert set(b["split"]) == {"train_loyo", "test"}
    assert b["p_outage"].between(0, 1).all()
    assert b["customer_hours_pred"].notna().all() and b["singles_pred"].notna().all()
    assert not preds.duplicated(["county_fips", "date", "scenario"]).any()
    assert set(preds.loc[preds["scenario"] == "D_mismatch", "split"]) == {"test"}
    assert {"driver_1", "driver_2", "driver_3"} <= set(preds.columns)
    assert (cfg.models_dir / "m1_B_day_ahead_calibration.json").is_file()
    assert (cfg.processed / "tail_predictions.parquet").is_file()
