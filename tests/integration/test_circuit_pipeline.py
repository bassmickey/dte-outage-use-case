"""Integration test: circuit_features.run then circuit_model.run on tiny SYNTHETIC inputs."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from outage.config import DEFAULT_SETTINGS, Config, load_config
from outage.features import circuit_features as cf
from outage.models import circuit_model as cm

pytestmark = pytest.mark.integration

N_CIRCUITS = 12
COUNTY = "26163"
IDS = [f"C{i:02d}" for i in range(N_CIRCUITS)]
GRID = pd.date_range("2021-01-01", "2024-12-31")
COUNTY_DAYS = pd.DatetimeIndex(
    np.concatenate([pd.date_range(f"{y}-06-01", periods=90) for y in (2021, 2022, 2023, 2024)])
)


def make_config(root: Path) -> Config:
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
            "circuit_model": {"driver_top_n": 5, "shap_sample": 500},
        },
    )
    config.ensure_dirs()
    return config


def make_condition_tables(
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tiny SYNTHETIC trim, inventory and replacement-event tables for the 12 circuits."""
    first = pd.Timestamp("2014-01-01")
    trims = pd.DataFrame(
        {
            "circuit_id": pd.Series(IDS + IDS[:6], dtype="str"),
            "trim_date": pd.Series(
                [first + pd.Timedelta(days=int(d)) for d in rng.integers(0, 2200, 18)]
            ).astype("datetime64[ns]"),
            "kind": pd.Series(["cycle"] * N_CIRCUITS + ["hotspot"] * 6, dtype="str"),
            "miles": 1.0,
        }
    )
    layout = (
        ("pole", ("",), 6),
        ("transformer", ("",), 2),
        ("cutout", ("porcelain", "polymer"), 4),
        ("arrester", ("sic", "mov"), 4),
        ("conductor", ("bare", "covered"), 4),
    )
    rows = []
    for cid in IDS:
        for asset_type, subtypes, n in layout:
            for k in range(n):
                install = pd.Timestamp("1950-01-01") + pd.Timedelta(
                    days=int(rng.integers(0, 24000))
                )
                rows.append(
                    (
                        f"{cid}-{asset_type}-{k}",
                        cid,
                        asset_type,
                        subtypes[k % len(subtypes)],
                        install,
                    )
                )
    equipment = pd.DataFrame(
        rows, columns=["asset_id", "circuit_id", "asset_type", "subtype", "install_date"]
    ).astype({"asset_id": "str", "circuit_id": "str", "asset_type": "str", "subtype": "str"})
    equipment["install_date"] = equipment["install_date"].astype("datetime64[ns]")
    poles = equipment[equipment["asset_type"] == "pole"].sample(20, random_state=5)
    events = pd.DataFrame(
        {
            "event_date": pd.Series(
                [
                    pd.Timestamp("2021-06-01") + pd.Timedelta(days=int(d))
                    for d in rng.integers(0, 1200, len(poles))
                ]
            ).astype("datetime64[ns]"),
            "circuit_id": poles["circuit_id"].to_numpy(),
            "asset_id": poles["asset_id"].to_numpy(),
            "asset_type": "pole",
            "kind": "inspection",
            "new_subtype": "",
        }
    )
    return trims, equipment, events


def write_raw_tables(config: Config) -> None:
    """Write the input tables; singles follow gusts and AMI sags warn of singles."""
    rng = np.random.default_rng(11)
    has_ami = np.array([1] * 9 + [0] * 3)
    circuits = pd.DataFrame(
        {
            "circuit_id": IDS,
            "county_fips": COUNTY,
            "lat": 42.5,
            "lon": -83.2,
            "length_mi": rng.uniform(5, 40, N_CIRCUITS),
            "pct_overhead": rng.uniform(0.3, 0.9, N_CIRCUITS),
            "tree_canopy_pct": rng.uniform(0.1, 0.6, N_CIRCUITS),
            "canopy_source": "nlcd",
            "tract_geoid": "26163500100",
            "n_customers": rng.integers(500, 3000, N_CIRCUITS),
            "voltage_kv": 13.2,
            "has_ami": has_ami,
            "rural": rng.integers(0, 2, N_CIRCUITS),
        }
    )
    gust = pd.Series(rng.normal(size=len(COUNTY_DAYS)), index=COUNTY_DAYS)
    county = pd.DataFrame({"county_fips": COUNTY, "date": COUNTY_DAYS})
    for j, name in enumerate(cf.WEATHER_FEATURES):
        county[name] = rng.normal(size=len(COUNTY_DAYS)) + j
    county["fc1_gust_max_mph"] = gust.to_numpy()
    county["leaf_on"] = (COUNTY_DAYS.month >= 6).astype(float)
    county["doy_sin"] = np.sin(2 * np.pi * COUNTY_DAYS.dayofyear / 365.25)
    county["doy_cos"] = np.cos(2 * np.pi * COUNTY_DAYS.dayofyear / 365.25)
    preds = pd.concat(
        [
            pd.DataFrame(
                {
                    "county_fips": COUNTY,
                    "date": COUNTY_DAYS,
                    "scenario": scenario,
                    "p_outage": 1 / (1 + np.exp(-gust.to_numpy())) * scale,
                    "customer_hours_pred": np.exp(gust.to_numpy()) * 10 * scale,
                }
            )
            for scenario, scale in (("B_day_ahead", 1.0), ("A_observed", 0.5))
        ],
        ignore_index=True,
    )

    n_days = len(GRID)
    gust_grid = gust.reindex(GRID).fillna(0.0).to_numpy()
    prob = 1 / (1 + np.exp(-(1.3 * gust_grid[:, None] - 2.5 + 0 * has_ami[None, :])))
    happens = rng.random((n_days, N_CIRCUITS)) < prob
    day_i, circ_i = np.nonzero(happens)
    singles = pd.DataFrame(
        {
            "circuit_id": np.array(IDS)[circ_i],
            "start_ts": (GRID[day_i] + pd.Timedelta(hours=14)).tz_localize("UTC"),
            "customers_affected": rng.integers(1, 20, len(day_i)),
            "hidden_behind_multiple": (rng.random(len(day_i)) < 0.3).astype(int),
            "county_fips": COUNTY,
            "date": GRID[day_i],
            "incipient_at_single": 0,
        }
    )

    sag = rng.poisson(0.1, (n_days, N_CIRCUITS)).astype(float)
    for lag in (3, 4, 5):  # sags precede the single by a few days
        sag[:-lag] += 2.0 * happens[lag:]
    ami_rows = []
    for c in np.flatnonzero(has_ami):
        frame = pd.DataFrame(
            {
                "circuit_id": IDS[c],
                "date": GRID,
                "momentary_count": rng.poisson(0.1, n_days).astype(float),
                "sag_count": sag[:, c],
                "last_gasp_restore_pairs": rng.poisson(0.02, n_days).astype(float),
                "voltage_std_pu": rng.normal(0.01, 0.002, n_days),
                "incipient_signature_count": rng.poisson(0.05, n_days).astype(float),
                "pct_meters_reporting": rng.normal(0.98, 0.01, n_days),
            }
        )
        miss = rng.random(n_days) < 0.02
        frame.loc[miss, list(cf.AMI_RAW)] = np.nan
        ami_rows.append(frame)
    ami = pd.concat(ami_rows, ignore_index=True)

    trims, equipment, equipment_events = make_condition_tables(rng)
    tables = {
        "circuits.parquet": circuits,
        "singles.parquet": singles,
        "ami_daily.parquet": ami,
        "trim_events.parquet": trims,
        "equipment.parquet": equipment,
        "equipment_events.parquet": equipment_events,
        "county_features.parquet": county,
        "county_predictions.parquet": preds,
    }
    for name, table in tables.items():
        table.to_parquet(config.processed / name, index=False)


def test_features_then_models_end_to_end(tmp_path: Path) -> None:
    # Arrange
    config = make_config(tmp_path)
    write_raw_tables(config)
    started = time.perf_counter()
    # Act
    feature_summary = cf.run(config)
    model_summary = cm.run(config)
    elapsed = time.perf_counter() - started
    day = pd.read_parquet(config.processed / cf.OUT_FILE)
    preds = pd.read_parquet(config.processed / cm.PREDICTIONS_FILE)
    payload = json.loads((config.models_dir / cm.METRICS_FILE).read_text(encoding="utf-8"))
    # Assert: feature table
    assert feature_summary["rows"] == N_CIRCUITS * len(COUNTY_DAYS) == len(day)
    assert set(cf.M5_FEATURES) <= set(day.columns)
    assert not cf.HIDDEN_COLUMNS & set(day.columns)
    assert day[cf.CONDITION_FEATURES].dtypes.map(lambda t: t == np.float32).all()
    assert day["pole_age_mean"].between(0, 120).all()
    assert day["veg_encroach_est"].between(0, 1).all()
    assert (day["trim_overdue_yrs"].dropna() >= 0).all()
    assert day["replacements_365d"].max() >= 1
    assert day.loc[day["has_ami"] == 0, cf.AMI_FEATURES].isna().all().all()
    assert day.loc[day["has_ami"] == 1, "sag_count_7d"].notna().any()
    assert 0.02 < day["y_single"].mean() < 0.9
    # Assert: predictions
    test_rows = int((day["date"].dt.year == 2024).sum())
    assert set(preds["model"]) == {"M4", "M5", "M5_cov50"}
    assert len(preds) == 3 * test_rows == 3 * model_summary["test_rows"]
    assert preds["risk"].between(0, 1).all()
    assert (preds["driver_1"] != "").any()
    # Assert: metrics
    assert set(payload) == {
        "models",
        "ami_uplift",
        "condition_uplift",
        "generator_ceiling",
        "notes",
    }
    for name in ("M4", "M5", "M5_cov50"):
        entry = payload["models"][name]
        assert {"pr_auc", "brier", "capture", "capture_hidden", "top_features"} <= set(entry)
        assert entry["pr_auc"] > entry["base_rate"] * 0.9
        assert (config.models_dir / f"{name.lower()}.txt").is_file()
        assert (config.models_dir / f"{name.lower()}_calibration.json").is_file()
    assert "capture_top_5pct_delta" in payload["ami_uplift"]
    assert elapsed < 60
