"""Unit tests for outage.sweep: work areas, sweep list, avoided trips and backtest.

The circuits are SYNTHETIC and tiny: eight circuits in two Michigan counties (26163 Wayne,
26161 Washtenaw) on three 2024 test days. Expected backtest numbers were counted by hand.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from outage import sweep
from outage.config import Config, load_config
from outage.contracts import write_table

pytestmark = pytest.mark.unit

# (circuit_id, county_fips, lat, lon, n_customers). C01 to C03 and C08 are in Wayne (Detroit
# area). C04 to C07 are in Washtenaw (Ann Arbor area). C05 is about 2.6 mi from C03; every other
# Washtenaw circuit is 8+ mi from every Wayne circuit.
CIRCUITS = [
    ("C01", "26163", 42.3314, -83.0458, 1800),
    ("C02", "26163", 42.3900, -83.1000, 1200),
    ("C03", "26163", 42.2500, -83.2500, 900),
    ("C04", "26161", 42.2808, -83.7430, 1500),
    ("C05", "26161", 42.2400, -83.3000, 800),
    ("C06", "26161", 42.3370, -83.8800, 600),
    ("C07", "26161", 42.3000, -83.6000, 1000),
    ("C08", "26163", 42.2000, -83.1500, 700),
]

D1, D2, D3 = "2024-07-10", "2024-07-11", "2024-07-12"

# (date, county_fips, p_outage) for scenario B_day_ahead. The 2023 row must be ignored.
COUNTY_ROWS = [
    (D1, "26163", 0.35),
    (D1, "26161", 0.05),
    (D2, "26163", 0.05),
    (D2, "26161", 0.35),
    (D3, "26163", 0.05),
    (D3, "26161", 0.05),
    ("2023-07-10", "26163", 0.90),
]

# (circuit_id, date, hidden_behind_multiple). The 2023 row must be ignored.
SINGLE_ROWS = [
    ("C01", D1, 0),
    ("C02", D1, 1),
    ("C03", D1, 1),
    ("C04", D1, 1),
    ("C05", D1, 0),
    ("C03", D2, 0),
    ("C07", D2, 1),
    ("C08", D2, 1),
    ("C01", D2, 0),
    ("C02", D3, 1),
    ("C06", D3, 0),
    ("C01", "2023-07-10", 0),
]

# Circuit risk per day, in CIRCUITS order (C01 .. C08).
M4_RISK = {
    D1: [0.50, 0.25, 0.10, 0.30, 0.22, 0.05, 0.21, 0.40],
    D2: [0.60, 0.45, 0.35, 0.30, 0.25, 0.10, 0.22, 0.80],
    D3: [0.30] * 8,
}
M5_RISK = {
    D1: [0.55, 0.10, 0.30, 0.30, 0.21, 0.05, 0.20, 0.40],
    D2: [0.60, 0.45, 0.15, 0.30, 0.25, 0.10, 0.22, 0.80],
    D3: [0.30] * 8,
}


def _circuits_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "circuit_id": [c[0] for c in CIRCUITS],
            "county_fips": [c[1] for c in CIRCUITS],
            "lat": [c[2] for c in CIRCUITS],
            "lon": [c[3] for c in CIRCUITS],
            "length_mi": 4.0,
            "pct_overhead": 0.8,
            "tree_canopy_pct": 30.0,
            "canopy_source": "nlcd",
            "tract_geoid": "26163500100",
            "n_customers": [c[4] for c in CIRCUITS],
            "voltage_kv": 12.47,
            "has_ami": 0,
        }
    )


def _singles_frame() -> pd.DataFrame:
    county = {c[0]: c[1] for c in CIRCUITS}
    return pd.DataFrame(
        {
            "circuit_id": [r[0] for r in SINGLE_ROWS],
            "start_ts": [
                pd.Timestamp(r[1], tz="UTC") + pd.Timedelta(hours=14) for r in SINGLE_ROWS
            ],
            "customers_affected": 100,
            "hidden_behind_multiple": [r[2] for r in SINGLE_ROWS],
            "county_fips": [county[r[0]] for r in SINGLE_ROWS],
            "date": pd.to_datetime([r[1] for r in SINGLE_ROWS]),
        }
    )


def _county_frame() -> pd.DataFrame:
    rows = [
        {
            "county_fips": fips,
            "date": pd.Timestamp(day),
            "scenario": "B_day_ahead",
            "p_outage": p,
            "customer_hours_pred": 10.0,
        }
        for day, fips, p in COUNTY_ROWS
    ]
    # Scenario A marks every county as a storm on every test day (tests the scenario filter).
    for day in (D1, D2, D3):
        for fips in ("26163", "26161"):
            rows.append(
                {
                    "county_fips": fips,
                    "date": pd.Timestamp(day),
                    "scenario": "A_same_day",
                    "p_outage": 0.99,
                    "customer_hours_pred": 10.0,
                }
            )
    return pd.DataFrame(rows)


def _circuit_frame() -> pd.DataFrame:
    rows = []
    for model, risk_by_day in (("M4", M4_RISK), ("M5", M5_RISK)):
        for day, risks in risk_by_day.items():
            for (cid, *_), risk in zip(CIRCUITS, risks, strict=True):
                rows.append(
                    {
                        "circuit_id": cid,
                        "date": pd.Timestamp(day),
                        "model": model,
                        "risk": risk,
                        "driver_1": "tree_canopy_pct",
                        "driver_2": "pole_age_mean",
                        "driver_3": "wind_gust_mph",
                    }
                )
    return pd.DataFrame(rows)


def _write_inputs(cfg: Config) -> None:
    proc = cfg.processed
    write_table(_circuits_frame(), proc / "circuits.parquet", "circuits")
    write_table(_singles_frame(), proc / "singles.parquet", "singles")
    write_table(_county_frame(), proc / "county_predictions.parquet")
    write_table(_circuit_frame(), proc / "circuit_predictions.parquet")


def _b_county(day: str) -> pd.DataFrame:
    frame = _county_frame()
    return frame[(frame["scenario"] == "B_day_ahead") & (frame["date"] == pd.Timestamp(day))]


def _day_preds(model: str, day: str) -> pd.DataFrame:
    frame = _circuit_frame()
    return frame[(frame["model"] == model) & (frame["date"] == pd.Timestamp(day))]


def _reconfigured(cfg: Config, **sections: dict) -> Config:
    """Same data folders as ``cfg`` with extra settings sections merged in."""
    overrides = {"paths": {"root": str(cfg.root)}, **sections}
    return load_config(cfg.source, overrides=overrides)


@pytest.fixture
def sweep_cfg(cfg: Config) -> Config:
    """conftest ``cfg`` (temporary data folders) with the tiny sweep inputs written to disk."""
    _write_inputs(cfg)
    return cfg


def test_haversine_detroit_to_ann_arbor_is_about_36_miles():
    # Arrange
    detroit = (42.3314, -83.0458)
    ann_arbor = (42.2808, -83.7430)

    # Act
    miles = sweep.haversine_miles(*detroit, *ann_arbor)

    # Assert
    assert float(miles) == pytest.approx(36.0, abs=2.0)


def test_haversine_is_vectorized_and_zero_for_identical_points():
    # Arrange
    lat = np.array([42.3314, 42.2808])
    lon = np.array([-83.0458, -83.7430])

    # Act
    same = sweep.haversine_miles(lat, lon, lat, lon)
    shifted = sweep.haversine_miles(lat, lon, lat + 0.1, lon)

    # Assert
    assert same.shape == (2,)
    assert np.allclose(same, 0.0)
    # 0.1 degree of latitude is about 6.9 miles.
    assert np.allclose(shifted, 0.1 * 69.1, rtol=0.02)


def test_work_areas_come_only_from_counties_over_threshold():
    # Arrange
    circuits = _circuits_frame()
    county_day = _b_county(D1)  # 26163 at 0.35, 26161 at 0.05

    # Act
    work = sweep.work_areas(county_day, circuits, storm_threshold=0.2)

    # Assert
    assert list(work.columns) == ["circuit_id", "lat", "lon", "county_fips"]
    assert set(work["county_fips"]) == {"26163"}
    assert sorted(work["circuit_id"]) == ["C01", "C02", "C03", "C08"]


def test_work_area_includes_county_exactly_at_threshold():
    # Arrange
    county_day = pd.DataFrame({"county_fips": ["26161"], "p_outage": [0.2]})
    circuits = _circuits_frame()

    # Act
    work = sweep.work_areas(county_day, circuits, storm_threshold=0.2)

    # Assert
    assert set(work["circuit_id"]) == {"C04", "C05", "C06", "C07"}


def test_distance_is_zero_inside_work_county_and_inf_without_work():
    # Arrange
    circuits = _circuits_frame()
    work = sweep.work_areas(_b_county(D1), circuits, storm_threshold=0.2)

    # Act
    dist = sweep.distance_to_work(circuits, work)
    no_work = sweep.distance_to_work(circuits, circuits.iloc[0:0])

    # Assert
    by_id = dict(zip(circuits["circuit_id"], dist, strict=True))
    assert by_id["C01"] == 0.0
    assert by_id["C08"] == 0.0
    # Nearest Wayne circuit to C05 is C03, about 2.6 miles away.
    assert 2.0 < by_id["C05"] < 3.2
    assert by_id["C04"] > 20.0
    assert dist.name == "distance_mi"
    assert dist.index.equals(circuits.index)
    assert np.isinf(no_work).all()


def test_sweep_list_applies_risk_threshold_and_radius():
    # Arrange
    circuits = _circuits_frame()
    work = sweep.work_areas(_b_county(D1), circuits, storm_threshold=0.2)
    preds = _day_preds("M4", D1)

    # Act
    within_5 = sweep.sweep_list(preds, circuits, work, risk_threshold=0.2, radius_miles=5)
    within_30 = sweep.sweep_list(preds, circuits, work, risk_threshold=0.2, radius_miles=30)

    # Assert
    # C03 (risk .10) is below the threshold; C04 (.30) and C07 (.21) are too far for 5 miles.
    assert set(within_5["circuit_id"]) == {"C01", "C02", "C05", "C08"}
    # Widening to 30 miles brings in C04 (about 25 mi) and C07 (about 18 mi).
    assert set(within_30["circuit_id"]) == {"C01", "C02", "C04", "C05", "C07", "C08"}


def test_sweep_list_is_ranked_by_risk_with_expected_singles():
    # Arrange
    circuits = _circuits_frame()
    work = sweep.work_areas(_b_county(D2), circuits, storm_threshold=0.2)
    preds = _day_preds("M4", D2)

    # Act
    out = sweep.sweep_list(preds, circuits, work, risk_threshold=0.2, radius_miles=5)

    # Assert
    assert list(out.columns) == sweep.SWEEP_COLUMNS
    assert list(out["circuit_id"]) == ["C03", "C04", "C05", "C07"]
    assert list(out["rank"]) == [1, 2, 3, 4]
    assert out["risk"].is_monotonic_decreasing
    assert np.allclose(out["expected_singles"], out["risk"])
    assert out.set_index("circuit_id").loc["C04", "distance_mi"] == 0.0
    assert 2.0 < out.set_index("circuit_id").loc["C03", "distance_mi"] < 3.2


def test_sweep_list_is_empty_without_work_areas():
    # Arrange
    circuits = _circuits_frame()
    no_work = sweep.work_areas(_b_county(D3), circuits, storm_threshold=0.2)
    preds = _day_preds("M4", D3)

    # Act
    out = sweep.sweep_list(preds, circuits, no_work, risk_threshold=0.2, radius_miles=5)

    # Assert
    assert out.empty
    assert list(out.columns) == sweep.SWEEP_COLUMNS


def test_avoided_trips_multiplies_expected_singles_by_cost():
    # Arrange
    sweep_df = pd.DataFrame({"expected_singles": [0.5, 0.4, 0.25, 0.22]})

    # Act
    out = sweep.avoided_trips(sweep_df, cost_per_truck_roll=100.0)

    # Assert
    assert out["circuits_swept"] == 4
    assert out["expected_avoided_trips"] == pytest.approx(1.37)
    assert out["estimated_savings"] == pytest.approx(137.0)
    assert out["cost_per_truck_roll"] == 100.0
    assert out["cost_is_placeholder"] is False


def test_avoided_trips_uses_flagged_placeholder_when_no_cost_given():
    # Arrange
    sweep_df = pd.DataFrame({"expected_singles": [1.0, 0.5]})

    # Act
    out = sweep.avoided_trips(sweep_df, placeholder_cost=500)

    # Assert
    assert out["cost_is_placeholder"] is True
    assert out["cost_per_truck_roll"] == 500.0
    assert out["estimated_savings"] == pytest.approx(750.0)
    assert "PLACEHOLDER" in out["note"]


def test_avoided_trips_rejects_missing_or_negative_cost():
    # Arrange
    sweep_df = pd.DataFrame({"expected_singles": [0.3]})

    # Act
    # Assert
    with pytest.raises(ValueError, match="placeholder"):
        sweep.avoided_trips(sweep_df)
    with pytest.raises(ValueError, match="positive"):
        sweep.avoided_trips(sweep_df, cost_per_truck_roll=-1.0)


def test_backtest_coverage_matches_hand_count_for_m4(sweep_cfg):
    # Arrange
    # Day 1 (Wayne storm): sweep C01, C08, C02, C05; singles C01, C02, C03, C04, C05.
    # Day 2 (Washtenaw storm): sweep C03, C04, C05, C07; singles C03, C07, C08, C01.
    # Day 3 (no storm): nothing swept; singles C02, C06.

    # Act
    res = sweep.backtest(sweep_cfg, "M4")

    # Assert
    assert res["n_days"] == 3
    assert res["singles"] == 11
    assert res["captured"] == 5
    assert res["coverage_all"] == pytest.approx(5 / 11)
    assert res["hidden_singles"] == 6
    assert res["hidden_captured"] == 2
    assert res["coverage_hidden"] == pytest.approx(2 / 6)
    assert res["avg_circuits_swept"] == pytest.approx(8 / 3)
    assert res["days_with_work"] == 2
    assert res["scenario"] == "B_day_ahead"
    assert res["thresholds"] == {
        "risk_threshold": 0.2,
        "radius_miles": 5.0,
        "storm_threshold": 0.2,
    }


def test_backtest_m5_covers_less_than_m4_on_the_same_singles(sweep_cfg):
    # Arrange
    m4 = sweep.backtest(sweep_cfg, "M4")

    # Act
    m5 = sweep.backtest(sweep_cfg, "M5")

    # Assert
    assert m5["captured"] == 4
    assert m5["coverage_all"] == pytest.approx(4 / 11)
    assert m5["hidden_captured"] == 2
    assert m5["coverage_hidden"] == pytest.approx(2 / 6)
    assert m5["avg_circuits_swept"] == pytest.approx(7 / 3)
    assert m5["coverage_all"] < m4["coverage_all"]


def test_storm_threshold_key_overrides_risk_threshold(sweep_cfg):
    # Arrange
    # Largest county probability in the test period is 0.35, so a 0.5 storm threshold leaves no
    # work areas on any day.
    strict = _reconfigured(sweep_cfg, sweep={"storm_threshold": 0.5})

    # Act
    res = sweep.backtest(strict, "M4")

    # Assert
    assert res["thresholds"]["storm_threshold"] == 0.5
    assert res["days_with_work"] == 0
    assert res["avg_circuits_swept"] == 0.0
    assert res["coverage_all"] == 0.0
    assert res["coverage_hidden"] == 0.0


def test_scenario_filter_selects_the_requested_county_scenario(sweep_cfg):
    # Arrange
    # Scenario A_same_day puts every county above threshold on every day.

    # Act
    res = sweep.backtest(sweep_cfg, "M4", scenario="A_same_day")

    # Assert
    assert res["scenario"] == "A_same_day"
    assert res["days_with_work"] == 3


def test_backtest_without_test_days_returns_none_metrics(sweep_cfg):
    # Arrange
    no_test_years = _reconfigured(sweep_cfg, years={"test": [2030]})

    # Act
    res = sweep.backtest(no_test_years, "M4")

    # Assert
    assert res["n_days"] == 0
    assert res["singles"] == 0
    assert res["coverage_all"] is None
    assert res["coverage_hidden"] is None
    assert res["avg_circuits_swept"] is None
    assert res["days_with_work"] == 0


def test_backtest_rejects_model_missing_from_predictions(sweep_cfg):
    # Arrange
    missing = "M9"

    # Act
    # Assert
    with pytest.raises(ValueError, match="M9"):
        sweep.backtest(sweep_cfg, missing)


def test_run_writes_json_summary_and_daily_parquet(sweep_cfg):
    # Arrange
    # Inputs are written by the sweep_cfg fixture.

    # Act
    out = sweep.run(sweep_cfg)

    # Assert
    json_path = sweep_cfg.models_dir / "sweep_backtest.json"
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert sorted(summary) == ["M4", "M5"]
    assert summary["M4"]["coverage_all"] == pytest.approx(5 / 11)
    assert summary["M5"]["captured"] == 4
    assert set(summary["M4"]) >= {
        "coverage_all",
        "coverage_hidden",
        "avg_circuits_swept",
        "days_with_work",
        "thresholds",
    }
    daily = pd.read_parquet(sweep_cfg.processed / "sweep_daily.parquet")
    assert list(daily.columns) == sweep.DAILY_COLUMNS
    assert len(daily) == 6
    assert int(daily.loc[daily["model"] == "M4", "captured"].sum()) == 5
    assert out["models"]["M4"]["captured"] == 5
    assert out["backtest_json"] == str(json_path)


def test_run_with_no_circuit_predictions_writes_empty_outputs(sweep_cfg):
    # Arrange
    write_table(_circuit_frame().iloc[0:0], sweep_cfg.processed / "circuit_predictions.parquet")

    # Act
    out = sweep.run(sweep_cfg)

    # Assert
    assert out["models"] == {}
    json_path = sweep_cfg.models_dir / "sweep_backtest.json"
    assert json.loads(json_path.read_text(encoding="utf-8")) == {}
    assert len(pd.read_parquet(sweep_cfg.processed / "sweep_daily.parquet")) == 0


@pytest.mark.parametrize(
    ("filename", "step"),
    [
        ("circuits.parquet", "synth"),
        ("singles.parquet", "synth"),
        ("county_predictions.parquet", "train-county"),
        ("circuit_predictions.parquet", "train-circuit"),
    ],
)
def test_missing_input_error_names_the_step_that_writes_it(sweep_cfg, filename, step):
    # Arrange
    (sweep_cfg.processed / filename).unlink()

    # Act
    # Assert
    with pytest.raises(FileNotFoundError, match=re.escape(f"`{step}`")):
        sweep.run(sweep_cfg)
