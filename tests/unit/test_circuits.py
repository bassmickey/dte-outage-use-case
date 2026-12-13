"""Unit tests for the synthetic circuit generator. Inputs are tiny parquet fixtures."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from outage.config import Config
from outage.contracts import read_table
from outage.synthetic import circuits as mod

pytestmark = pytest.mark.unit

WAYNE, WASHTENAW, HURON = "26163", "26161", "26063"
TINY = (WAYNE, WASHTENAW, HURON)
EXPECTED_CIRCUITS = {WAYNE: 20, WASHTENAW: 5, HURON: 2}
EXPECTED_CUSTOMERS = {WAYNE: 36000, WASHTENAW: 9000, HURON: 3600}


def _seed(cfg: Config, *, drop_tracts_for: str | None = None) -> None:
    """Write tiny counties, tracts and county_customers tables; limit the DTE list to TINY."""
    cfg.settings["dte"]["counties"] = {
        fips: spec for fips, spec in cfg.get("dte.counties").items() if fips in TINY
    }
    counties = pd.DataFrame(
        {
            "county_fips": [WAYNE, WASHTENAW, HURON],
            "county": ["Wayne", "Washtenaw", "Huron"],
            "land_area_sqmi": [612.0, 710.0, 835.0],
            "pop_lat": [42.30, 42.25, 43.95],
            "pop_lon": [-83.25, -83.75, -83.00],
            "population": [1749000, 367000, 31000],
        }
    )
    tracts = pd.DataFrame(
        {
            "tract_geoid": [
                "26163000100",
                "26163000200",
                "26163000300",
                "26161000100",
                "26161000200",
                "26063000100",
            ],
            "county_fips": [WAYNE, WAYNE, WAYNE, WASHTENAW, WASHTENAW, HURON],
            "population": [4000.0, 4000.0, 200.0, 1000.0, 500.0, 1500.0],
            "lat": [42.330, 42.335, 42.600, 42.280, 42.250, 43.900],
            "lon": [-83.050, -83.055, -83.300, -83.740, -83.700, -82.900],
        }
    )
    if drop_tracts_for is not None:
        tracts = tracts[tracts["county_fips"] != drop_tracts_for]
    customers = pd.DataFrame(
        {"county_fips": [WAYNE, WASHTENAW, HURON], "customers": [36000, 9000, 7200]}
    )
    counties.to_parquet(cfg.processed / "counties.parquet", index=False)
    tracts.to_parquet(cfg.processed / "tracts.parquet", index=False)
    customers.to_parquet(cfg.processed / "county_customers.parquet", index=False)


def _outputs(cfg: Config) -> tuple:
    return (cfg.processed / "circuits.parquet",)


def _clear_outputs(cfg: Config) -> None:
    for path in _outputs(cfg):
        path.unlink(missing_ok=True)


@pytest.mark.parametrize(
    ("total", "expected"),
    [(0, 0), (1, 1), (1000, 1), (2701, 2), (3600, 2), (36000, 20)],
)
def test_circuits_for_county_divides_customers_by_1800(total, expected):
    # Arrange
    per_circuit = 1800
    # Act
    got = mod.circuits_for_county(total, per_circuit)
    # Assert
    assert got == expected


def test_dte_customer_totals_apply_share_and_name_missing_county():
    # Arrange
    dte = {WAYNE: {"name": "Wayne", "share": 1.0}, HURON: {"name": "Huron", "share": 0.5}}
    customers = pd.DataFrame({"county_fips": [WAYNE, HURON], "customers": [36000, 7200]})
    missing = {"26157": {"name": "Tuscola", "share": 1.0}}
    # Act
    totals = mod.dte_customer_totals(dte, customers)
    # Assert
    assert totals == {WAYNE: 36000, HURON: 3600}
    with pytest.raises(ValueError, match="26157"):
        mod.dte_customer_totals(missing, customers)


def test_run_makes_circuits_from_customers_times_share(cfg):
    # Arrange
    _seed(cfg)
    # Act
    result = mod.run(cfg)
    # Assert
    assert result == {"circuits": 27, "per_county": EXPECTED_CIRCUITS, "real_canopy": 0}


def test_customer_totals_preserved_per_county(cfg):
    # Arrange
    _seed(cfg)
    # Act
    mod.run(cfg)
    circuits = read_table(cfg.processed / "circuits.parquet", "circuits")
    # Assert
    totals = circuits.groupby("county_fips")["n_customers"].sum().to_dict()
    assert totals == EXPECTED_CUSTOMERS
    assert (circuits["n_customers"] >= 1).all()


def test_attributes_in_valid_ranges(cfg):
    # Arrange
    _seed(cfg)
    # Act
    mod.run(cfg)
    circuits = read_table(cfg.processed / "circuits.parquet", "circuits")
    # Assert
    assert circuits["length_mi"].gt(0).all()
    assert circuits["pct_overhead"].between(0.0, 1.0).all()
    assert circuits["tree_canopy_pct"].between(0.0, 1.0).all()
    assert circuits["canopy_source"].eq("synthetic").all()  # no canopy tiles in this world
    assert circuits["tract_geoid"].str.startswith(tuple(TINY)).all()
    assert set(circuits["voltage_kv"]) <= {4.8, 13.2}
    assert circuits["has_ami"].eq(1).all()  # ami_coverage is 1.0 in synthetic.yaml
    assert set(circuits["rural"]) <= {0, 1}
    assert circuits["lat"].between(41.5, 47.0).all()


def test_rural_circuits_longer_with_more_overhead_and_canopy(cfg):
    # Arrange
    syn = cfg.syn("circuits")
    rural = np.r_[np.ones(3000, dtype=bool), np.zeros(3000, dtype=bool)]
    rng = np.random.default_rng(1)
    # Act
    df = mod.draw_attributes(rng, rural, syn)
    # Assert
    r, u = df.loc[rural], df.loc[~rural]
    assert r["length_mi"].mean() > u["length_mi"].mean()
    assert r["pct_overhead"].mean() > u["pct_overhead"].mean()
    assert r["tree_canopy_pct"].mean() > u["tree_canopy_pct"].mean()


def test_jitter_distance_within_bounds():
    # Arrange
    rng = np.random.default_rng(2)
    lat = np.full(2000, 42.33)
    lon = np.full(2000, -83.05)
    # Act
    new_lat, new_lon = mod.jitter_points(rng, lat, lon, 0.5, 3.0)
    dist = mod.haversine_km(lat, lon, new_lat, new_lon)
    # Assert
    assert dist.min() >= 0.5 - 1e-3
    assert dist.max() <= 3.0 + 1e-3
    assert dist.max() - dist.min() > 2.0


def test_local_density_counts_tracts_within_3km_only():
    # Arrange
    lat = np.array([42.0, 42.01, 42.5])
    lon = np.array([-83.0, -83.0, -83.0])
    pop = np.array([1000.0, 4000.0, 100.0])
    expected_area = np.pi * 3.0**2 / 2.589988110336
    # Act
    density = mod.local_density_per_sqmi(lat, lon, lat, lon, pop)
    # Assert
    np.testing.assert_allclose(density, np.array([5000.0, 5000.0, 100.0]) / expected_area)


def test_sample_locations_marks_isolated_tract_rural_and_dense_tract_urban():
    # Arrange
    rng = np.random.default_rng(3)
    tract = pd.DataFrame(
        {"tract_geoid": ["26163000100"], "population": [1000.0], "lat": [42.0], "lon": [-83.0]}
    )
    neighbour = pd.DataFrame(
        {"tract_geoid": ["26163000200"], "population": [4000.0], "lat": [42.01], "lon": [-83.0]}
    )
    dense_all = pd.concat([tract, neighbour], ignore_index=True)
    # Act
    isolated = mod.sample_locations(rng, tract, tract, 50, (0.5, 3.0), 300.0)
    dense = mod.sample_locations(rng, tract, dense_all, 50, (0.5, 3.0), 300.0)
    # Assert
    assert isolated["rural"].eq(1).all()
    assert dense["rural"].eq(0).all()
    assert (isolated["lat"] - 42.0).abs().max() < 0.05
    assert isolated["tract_geoid"].eq("26163000100").all()


@pytest.mark.parametrize(("total", "n"), [(100, 7), (1, 1), (50000, 20)])
def test_split_customers_is_exact_and_at_least_one_each(total, n):
    # Arrange
    rng = np.random.default_rng(4)
    # Act
    got = mod.split_customers(rng, total, n)
    # Assert
    assert got.size == n
    assert got.sum() == total
    assert (got >= 1).all()


def test_split_customers_with_no_circuits_is_empty():
    # Arrange
    rng = np.random.default_rng(4)
    # Act
    got = mod.split_customers(rng, 0, 0)
    # Assert
    assert got.size == 0


def _canopy_index(cfg: Config) -> None:
    pd.DataFrame({"year": [2018]}).to_parquet(cfg.processed / "canopy_tiles.parquet", index=False)


def test_real_canopy_replaces_the_draw_where_nlcd_has_a_value(cfg):
    # Arrange
    _canopy_index(cfg)
    circuits = pd.DataFrame(
        {"lat": [42.3, 42.4, 42.5], "lon": [-83.1] * 3, "tree_canopy_pct": [0.2, 0.2, 0.2]}
    )
    seen = {}

    def sampler(cfg_, lat, lon, year):
        seen["year"] = year
        return np.array([55.0, np.nan, 130.0])

    # Act
    canopy, labels = mod.real_canopy(cfg, circuits, sampler=sampler)
    # Assert
    assert seen["year"] == cfg.syn("circuits.canopy_year")
    assert canopy.tolist() == [0.55, 0.2, 1.0]
    assert labels.tolist() == ["NLCD 2018", "synthetic", "NLCD 2018"]


def test_real_canopy_without_an_index_keeps_every_draw(cfg):
    # Arrange
    circuits = pd.DataFrame({"lat": [42.3], "lon": [-83.1], "tree_canopy_pct": [0.4]})
    # Act
    canopy, labels = mod.real_canopy(cfg, circuits, sampler=lambda *a: np.array([90.0]))
    # Assert
    assert canopy.tolist() == [0.4]
    assert labels.tolist() == ["synthetic"]


def test_run_uses_the_canopy_sampler_and_reruns_when_the_index_is_newer(cfg, monkeypatch):
    # Arrange
    import outage.ingest.canopy as canopy_mod

    _seed(cfg)
    mod.run(cfg)
    _canopy_index(cfg)
    later = (cfg.processed / "circuits.parquet").stat().st_mtime + 10
    os.utime(cfg.processed / "canopy_tiles.parquet", (later, later))
    monkeypatch.setattr(
        canopy_mod, "sample_canopy", lambda cfg_, lat, lon, year: np.full(len(lat), 40.0)
    )
    # Act
    result = mod.run(cfg)
    circuits = read_table(cfg.processed / "circuits.parquet", "circuits")
    # Assert
    assert result["real_canopy"] == 27
    assert circuits["tree_canopy_pct"].eq(0.4).all()
    assert circuits["canopy_source"].eq("NLCD 2018").all()


def test_circuits_table_passes_contract_with_unique_ids(cfg):
    # Arrange
    _seed(cfg)
    # Act
    mod.run(cfg)
    circuits = read_table(cfg.processed / "circuits.parquet", "circuits")
    # Assert
    assert circuits["circuit_id"].is_unique
    assert circuits["circuit_id"].str.match(r"^\d{5}-\d{4}$").all()
    assert {"rural", "county"} <= set(circuits.columns)


def test_same_seed_gives_identical_outputs(cfg):
    # Arrange
    _seed(cfg)
    mod.run(cfg)
    first = pd.read_parquet(cfg.processed / "circuits.parquet")
    _clear_outputs(cfg)
    # Act
    mod.run(cfg)
    second = pd.read_parquet(cfg.processed / "circuits.parquet")
    # Assert
    pd.testing.assert_frame_equal(first, second)


def test_different_seed_changes_circuits(cfg):
    # Arrange
    _seed(cfg)
    mod.run(cfg)
    first = pd.read_parquet(cfg.processed / "circuits.parquet")
    _clear_outputs(cfg)
    cfg.synthetic["seed"] = 99
    # Act
    mod.run(cfg)
    second = pd.read_parquet(cfg.processed / "circuits.parquet")
    # Assert
    assert not first["lat"].equals(second["lat"])


def test_with_ami_coverage_sets_requested_fraction_deterministically():
    # Arrange
    df = pd.DataFrame(
        {"circuit_id": [f"c{i}" for i in range(100)], "has_ami": np.ones(100, dtype=np.int64)}
    )
    # Act
    half = mod.with_ami_coverage(df, 0.5, seed=5)
    again = mod.with_ami_coverage(df, 0.5, seed=5)
    none = mod.with_ami_coverage(df, 0.0, seed=5)
    # Assert
    assert half["has_ami"].sum() == 50
    assert half["has_ami"].equals(again["has_ami"])
    assert none["has_ami"].sum() == 0
    assert df["has_ami"].sum() == 100  # input frame is not modified


def test_with_ami_coverage_rejects_fraction_outside_0_1():
    # Arrange
    df = pd.DataFrame({"circuit_id": ["c0"], "has_ami": [1]})
    # Act / Assert
    with pytest.raises(ValueError, match="between 0 and 1"):
        mod.with_ami_coverage(df, 1.5, seed=1)


@pytest.mark.parametrize(
    ("missing", "command"),
    [
        ("counties", "download-census"),
        ("tracts", "download-census"),
        ("county_customers", "download-eaglei"),
    ],
)
def test_missing_input_error_names_the_cli_command(cfg, missing, command):
    # Arrange
    _seed(cfg)
    (cfg.processed / f"{missing}.parquet").unlink()
    # Act / Assert
    with pytest.raises(FileNotFoundError, match=command):
        mod.run(cfg)


def test_existing_outputs_are_reused_without_inputs(cfg):
    # Arrange
    _seed(cfg)
    first = mod.run(cfg)
    for name in ("counties", "tracts", "county_customers"):
        (cfg.processed / f"{name}.parquet").unlink()
    # Act
    second = mod.run(cfg)
    # Assert
    assert second == first
    assert all(path.is_file() for path in _outputs(cfg))


def test_county_without_tracts_is_an_error(cfg):
    # Arrange
    _seed(cfg, drop_tracts_for=HURON)
    # Act / Assert
    with pytest.raises(ValueError, match=HURON):
        mod.run(cfg)
