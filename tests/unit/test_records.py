"""Unit tests for the synthetic condition-records step. Inputs are tiny tables."""

from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd
import pytest

from outage.config import Config
from outage.contracts import CONTRACTS, read_table
from outage.synthetic import records as mod

pytestmark = pytest.mark.unit

START, END = "2024-01-01", "2024-03-31"
N_CIRCUITS = 6


def _seed(cfg: Config, *, with_tracts: bool = True) -> Config:
    cfg.synthetic["start_date"] = START
    cfg.synthetic["end_date"] = END
    cfg.synthetic["condition"]["burn_in_start"] = "2021-01-01"
    rng = np.random.default_rng(3)
    ids = [f"26163-{i:04d}" for i in range(N_CIRCUITS)]
    circuits = pd.DataFrame(
        {
            "circuit_id": ids,
            "county_fips": "26163",
            "lat": 42.3 + rng.random(N_CIRCUITS) * 0.1,
            "lon": -83.1 + rng.random(N_CIRCUITS) * 0.1,
            "length_mi": rng.uniform(3.0, 8.0, N_CIRCUITS),
            "pct_overhead": rng.uniform(0.4, 0.9, N_CIRCUITS),
            "tree_canopy_pct": rng.uniform(0.05, 0.6, N_CIRCUITS),
            "canopy_source": "NLCD 2018",
            "tract_geoid": ["26163000100"] * 3 + ["26163000200"] * 3,
            "n_customers": 1800,
            "voltage_kv": 13.2,
            "has_ami": 1,
        }
    )
    circuits.to_parquet(cfg.processed / "circuits.parquet", index=False)
    if with_tracts:
        bins = [c.name for c in CONTRACTS["tract_year_built"] if c.name.startswith("built_")]
        old = dict.fromkeys(bins, 0.0) | {"built_1939_earlier": 900.0, "built_1950_1959": 100.0}
        new = dict.fromkeys(bins, 0.0) | {"built_2000_2009": 800.0, "built_2010_2019": 200.0}
        tracts = pd.DataFrame(
            [
                {"tract_geoid": "26163000100", "county_fips": "26163", **old},
                {"tract_geoid": "26163000200", "county_fips": "26163", **new},
            ]
        )
        tracts["units_total"] = 1000.0
        tracts["median_year_built"] = [1935.0, 2005.0]
        tracts.to_parquet(cfg.processed / "tract_year_built.parquet", index=False)
    return cfg


@pytest.fixture
def world(cfg: Config) -> Config:
    return _seed(cfg)


def test_run_writes_every_record_table_under_its_contract(world: Config) -> None:
    # Arrange
    n_days = len(pd.date_range(START, END))
    # Act
    summary = mod.run(world)
    tables = {
        name: read_table(world.processed / fname, name) for name, fname in mod.RECORD_FILES.items()
    }
    # Assert
    assert summary["skipped"] is False and summary["circuits"] == N_CIRCUITS
    assert summary["assets"] == len(tables["equipment"]) == len(tables["equipment_hidden"])
    assert summary["trims"] == len(tables["trim_events"]) > 0
    assert len(tables["condition_hidden"]) == N_CIRCUITS * n_days
    assert set(tables["condition_hidden"]["circuit_id"]) == set(tables["equipment"]["circuit_id"])
    assert "frailty" not in tables["equipment"].columns
    assert {"pole_age_mean", "pole_share_over_50", "poles"} <= set(summary)


def test_health_is_static_part_minus_vegetation_and_equipment(world: Config) -> None:
    # Arrange
    coef = world.syn("condition.health")
    # Act
    mod.run(world)
    hidden = read_table(world.processed / "condition_hidden.parquet", "condition_hidden")
    # Assert
    rebuilt = (
        hidden["health_static"]
        - float(coef["veg_coef"]) * hidden["veg_encroach"]
        - float(coef["equip_coef"]) * hidden["equip_log_hazard"]
    )
    assert np.allclose(rebuilt, hidden["health"], atol=1e-5)
    static_per_circuit = hidden.groupby("circuit_id")["health_static"].agg(["min", "max"])
    assert np.allclose(static_per_circuit["min"], static_per_circuit["max"], atol=1e-5)
    assert hidden["veg_encroach"].between(0.0, 1.0).all()


def test_old_tracts_get_older_equipment(world: Config) -> None:
    # Arrange / Act
    mod.run(world)
    equipment = read_table(world.processed / "equipment.parquet", "equipment")
    circuits = pd.read_parquet(world.processed / "circuits.parquet")
    # Assert
    merged = equipment.merge(circuits[["circuit_id", "tract_geoid"]], on="circuit_id")
    median_install = merged.groupby("tract_geoid")["install_date"].median()
    assert median_install["26163000100"] < median_install["26163000200"]


def test_missing_tract_table_falls_back_with_a_warning(cfg: Config, caplog) -> None:
    # Arrange
    _seed(cfg, with_tracts=False)
    # Act
    with caplog.at_level(logging.WARNING, logger="outage.synthetic.records"):
        summary = mod.run(cfg)
    # Assert
    assert summary["assets"] > 0
    assert "tract_year_built.parquet is missing" in caplog.text


def test_same_seed_gives_identical_records(world: Config) -> None:
    # Arrange
    mod.run(world)
    first = pd.read_parquet(world.processed / "equipment_events.parquet")
    hidden_first = pd.read_parquet(world.processed / "condition_hidden.parquet")
    for path in world.processed.glob("*.parquet"):
        if path.name in mod.RECORD_FILES.values():
            path.unlink()
    # Act
    mod.run(world)
    # Assert
    pd.testing.assert_frame_equal(
        first, pd.read_parquet(world.processed / "equipment_events.parquet")
    )
    pd.testing.assert_frame_equal(
        hidden_first, pd.read_parquet(world.processed / "condition_hidden.parquet")
    )


def test_second_run_skips_until_an_input_is_newer(world: Config) -> None:
    # Arrange
    mod.run(world)
    skipped = mod.run(world)
    later = (world.processed / "trim_events.parquet").stat().st_mtime + 10
    os.utime(world.processed / "circuits.parquet", (later, later))
    # Act
    rebuilt = mod.run(world)
    # Assert
    assert skipped == {"skipped": True}
    assert rebuilt["skipped"] is False


def test_missing_circuits_names_the_synth_step(cfg: Config) -> None:
    # Arrange: nothing written
    # Act / Assert
    with pytest.raises(FileNotFoundError, match="python -m outage synth"):
        mod.run(cfg)
