"""Synthetic DTE circuit layer: one row per distribution circuit, with REAL canopy where available.

SYNTHETIC DATA. No circuit in this module is a real DTE circuit. Only the county-level inputs are
real (census county and tract tables, and EAGLE-I/MCC customer counts), plus the tree canopy at each
circuit's location: REAL NLCD Tree Canopy Cover (USFS) sampled at the invented point when
``download-condition`` has fetched it. Every circuit's location and other attributes are invented
with a seeded random generator.

How the data is generated (every coefficient lives in config/synthetic.yaml, block ``circuits``):

1. Circuits per county = max(1, round(DTE customers / customers_per_circuit)), where DTE customers
   = county customers x DTE share (``dte.counties`` in config/settings.yaml).
2. Each circuit is placed on a census tract drawn with probability proportional to tract
   population, then offset by ``jitter_km`` (uniform distance, uniform bearing).
3. A circuit is rural when the population within 3 km of its tract, divided by that circle's area
   in square miles, is below ``rural_density_per_sqmi``. Rural circuits get longer lines, more
   overhead construction and more tree cover on average.
4. Other attributes come from the configured distributions. A county's customers are split across
   its circuits so the county total is preserved exactly. Each circuit keeps the census tract it
   was placed on (``tract_geoid``), which links it to the REAL ACS year-built proxy.
5. ``tree_canopy_pct`` (0-1) is REAL NLCD canopy of year ``circuits.canopy_year``, the mean within
   ``condition_data.canopy.sample_radius_m`` of the point (``canopy_source`` = "NLCD <year>").
   Without canopy tiles, or where the sample has no valid pixel (water), the beta draw of step 4
   is kept (``canopy_source`` = "synthetic").
6. Trim history, equipment and the hidden time-varying health score come from
   :mod:`outage.synthetic.condition` (see ``condition_tables``); none of them is drawn here.

Outputs in ``data/processed``: ``circuits.parquet`` (contract "circuits"). Output is deterministic
for a given seed in ``synthetic.yaml``.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from outage.config import Config
from outage.contracts import read_table, write_table

logger = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0088
KM_PER_DEG_LAT = EARTH_RADIUS_KM * np.pi / 180.0
KM2_PER_SQMI = 2.589988110336
DENSITY_RADIUS_KM = 3.0
# Dirichlet concentration for uneven customer splits (not in synthetic.yaml; see report).
CUSTOMER_SPLIT_CONCENTRATION = 4.0  # default; config circuits.customer_split_concentration

# table name -> (CLI command that produces it, contract name)
_INPUTS: dict[str, tuple[str, str]] = {
    "counties": ("download-census", "counties"),
    "tracts": ("download-census", "tracts"),
    "county_customers": ("download-eaglei", "county_customers"),
}


def circle_area_sqmi(radius_km: float) -> float:
    """Area of a circle with ``radius_km`` in square miles."""
    return float(np.pi * radius_km**2 / KM2_PER_SQMI)


def haversine_km(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> np.ndarray:
    """Great-circle distance in km; inputs broadcast like numpy arrays."""
    phi1 = np.radians(np.asarray(lat1, dtype=float))
    phi2 = np.radians(np.asarray(lat2, dtype=float))
    dphi = phi2 - phi1
    dlmb = np.radians(np.asarray(lon2, dtype=float) - np.asarray(lon1, dtype=float))
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def local_density_per_sqmi(
    lat: np.ndarray,
    lon: np.ndarray,
    all_lat: np.ndarray,
    all_lon: np.ndarray,
    all_pop: np.ndarray,
    radius_km: float = DENSITY_RADIUS_KM,
) -> np.ndarray:
    """For each point: population of all tracts within ``radius_km``, divided by the circle area."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    dist = haversine_km(lat[:, None], lon[:, None], all_lat[None, :], all_lon[None, :])
    pop_within = np.where(dist <= radius_km, all_pop[None, :], 0.0).sum(axis=1)
    return pop_within / circle_area_sqmi(radius_km)


def jitter_points(
    rng: np.random.Generator,
    lat: np.ndarray,
    lon: np.ndarray,
    km_min: float,
    km_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Offset each point by a uniform distance in [km_min, km_max] at a uniform bearing."""
    dist = rng.uniform(km_min, km_max, size=lat.size)
    bearing = rng.uniform(0.0, 2 * np.pi, size=lat.size)
    new_lat = lat + dist * np.cos(bearing) / KM_PER_DEG_LAT
    new_lon = lon + dist * np.sin(bearing) / (KM_PER_DEG_LAT * np.cos(np.radians(lat)))
    return new_lat, new_lon


def circuits_for_county(total_customers: int, customers_per_circuit: int) -> int:
    """max(1, round(customers / customers_per_circuit)); never more circuits than customers."""
    return min(max(1, round(total_customers / customers_per_circuit)), total_customers)


def dte_customer_totals(
    dte_counties: Mapping[str, Mapping[str, Any]],
    county_customers: pd.DataFrame,
) -> dict[str, int]:
    """DTE customers per county (county customers x DTE share), rounded to whole customers."""
    customers = dict(
        zip(county_customers["county_fips"], county_customers["customers"], strict=True)
    )
    totals: dict[str, int] = {}
    for fips in sorted(dte_counties):
        key = str(fips)
        if key not in customers:
            name = dte_counties[fips].get("name", "")
            raise ValueError(f"county_customers has no row for DTE county {key} ({name})")
        totals[key] = int(round(float(customers[key]) * float(dte_counties[fips]["share"])))
    return totals


def sample_locations(
    rng: np.random.Generator,
    county_tracts: pd.DataFrame,
    all_tracts: pd.DataFrame,
    n: int,
    jitter_km: tuple[float, float],
    rural_density: float,
) -> pd.DataFrame:
    """Place ``n`` circuits on population-weighted tracts of one county, then jitter them.

    Returns columns ``lat``, ``lon``, ``rural`` (int 0/1, from the sampled tract's density) and
    ``tract_geoid`` (the tract the circuit was placed on).
    """
    pop = county_tracts["population"].to_numpy(dtype=float)
    pick = rng.choice(len(county_tracts), size=n, p=pop / pop.sum())
    tract_lat = county_tracts["lat"].to_numpy(dtype=float)
    tract_lon = county_tracts["lon"].to_numpy(dtype=float)
    density = local_density_per_sqmi(
        tract_lat,
        tract_lon,
        all_tracts["lat"].to_numpy(dtype=float),
        all_tracts["lon"].to_numpy(dtype=float),
        all_tracts["population"].to_numpy(dtype=float),
    )
    rural_tract = density < rural_density
    lat, lon = jitter_points(rng, tract_lat[pick], tract_lon[pick], *jitter_km)
    return pd.DataFrame(
        {
            "lat": lat,
            "lon": lon,
            "rural": rural_tract[pick].astype(np.int64),
            "tract_geoid": county_tracts["tract_geoid"].to_numpy(dtype=object)[pick],
        },
    )


def _by_class(rural: np.ndarray, spec: Mapping[str, Mapping[str, float]], key: str) -> np.ndarray:
    """Per-circuit value of ``spec[class][key]`` for each circuit's rural or urban class."""
    return np.where(rural, spec["rural"][key], spec["urban"][key]).astype(float)


def draw_attributes(
    rng: np.random.Generator,
    rural: np.ndarray,
    syn: Mapping[str, Any],
) -> pd.DataFrame:
    """Draw length, overhead share, canopy (fallback for REAL canopy), voltage and AMI flag.

    ``rural`` is a boolean array with one entry per circuit. Customer counts are handled by
    :func:`split_customers`.
    """
    rural = np.asarray(rural, dtype=bool)
    n = rural.size
    length_cfg = syn["length_mi_lognormal"]
    overhead_cfg = syn["pct_overhead_beta"]
    canopy_cfg = syn["tree_canopy_beta"]
    voltage_choices = np.asarray(syn["voltage_kv_choices"], dtype=float)
    voltage_probs = np.asarray(syn["voltage_kv_probs"], dtype=float)
    return pd.DataFrame(
        {
            # config "mean" is used as the lognormal median
            "length_mi": rng.lognormal(
                np.log(_by_class(rural, length_cfg, "mean")),
                _by_class(rural, length_cfg, "sigma"),
            ),
            "pct_overhead": rng.beta(
                _by_class(rural, overhead_cfg, "a"), _by_class(rural, overhead_cfg, "b")
            ),
            "tree_canopy_pct": rng.beta(
                _by_class(rural, canopy_cfg, "a"), _by_class(rural, canopy_cfg, "b")
            ),
            "voltage_kv": rng.choice(voltage_choices, size=n, p=voltage_probs),
            "has_ami": (rng.random(n) < syn["ami_coverage"]).astype(np.int64),
        }
    )


def split_customers(
    rng: np.random.Generator,
    total: int,
    n: int,
    concentration: float = CUSTOMER_SPLIT_CONCENTRATION,
) -> np.ndarray:
    """Split ``total`` customers over ``n`` circuits: each gets at least 1 and the sum is exact."""
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    shares = rng.dirichlet(np.full(n, concentration))
    extra = rng.multinomial(total - n, shares)
    return (extra + 1).astype(np.int64)


def build_county(
    rng: np.random.Generator,
    fips: str,
    name: str,
    total_customers: int,
    county_tracts: pd.DataFrame,
    all_tracts: pd.DataFrame,
    syn: Mapping[str, Any],
) -> pd.DataFrame:
    """Synthetic circuits of one DTE county (public circuit table)."""
    n = circuits_for_county(total_customers, syn["customers_per_circuit"])
    loc = sample_locations(
        rng,
        county_tracts,
        all_tracts,
        n,
        tuple(syn["jitter_km"]),
        float(syn["rural_density_per_sqmi"]),
    )
    rural = loc["rural"].to_numpy(dtype=bool)
    attrs = draw_attributes(rng, rural, syn)
    concentration = float(syn.get("customer_split_concentration", CUSTOMER_SPLIT_CONCENTRATION))
    attrs.insert(0, "n_customers", split_customers(rng, total_customers, n, concentration))
    ids = [f"{fips}-{i:04d}" for i in range(1, n + 1)]
    circuits = pd.DataFrame(
        {
            "circuit_id": ids,
            "county_fips": [fips] * n,
            "county": [name] * n,
            "lat": loc["lat"].to_numpy(dtype=float),
            "lon": loc["lon"].to_numpy(dtype=float),
            "rural": rural.astype(np.int64),
            "tract_geoid": loc["tract_geoid"].astype("str").to_numpy(),
        }
    )
    return pd.concat([circuits, attrs], axis=1)


def with_ami_coverage(circuits: pd.DataFrame, coverage: float, seed: int) -> pd.DataFrame:
    """Copy of ``circuits`` where exactly round(coverage x n) circuits have AMI, chosen by seed."""
    if not 0.0 <= coverage <= 1.0:
        raise ValueError(f"coverage must be between 0 and 1, got {coverage}")
    out = circuits.copy()
    n = len(out)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(n, size=round(coverage * n), replace=False)
    flags = np.zeros(n, dtype=np.int64)
    flags[chosen] = 1
    out["has_ami"] = flags
    return out


def _load_inputs(cfg: Config) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for name, (command, contract) in _INPUTS.items():
        path = cfg.processed / f"{name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run `python -m outage {command}` first")
        tables[name] = read_table(path, contract)
    return tables


def _summary(circuits: pd.DataFrame) -> dict[str, Any]:
    counts = Counter(circuits["county_fips"])
    return {
        "circuits": len(circuits),
        "per_county": {fips: int(count) for fips, count in sorted(counts.items())},
        "real_canopy": int((circuits["canopy_source"] != "synthetic").sum()),
    }


def real_canopy(
    cfg: Config, circuits: pd.DataFrame, sampler: Any = None
) -> tuple[np.ndarray, np.ndarray]:
    """REAL NLCD canopy (0-1) at each circuit point and a source label per circuit.

    Uses canopy year ``circuits.canopy_year`` (before the first simulated day, so it is known for
    every forecast day). Circuits whose sample has no valid pixel keep their synthetic draw; with
    no canopy index on disk every circuit keeps it. Labels: "NLCD <year>" or "synthetic".
    """
    fallback = circuits["tree_canopy_pct"].to_numpy(dtype=float)
    synthetic = np.full(len(circuits), "synthetic", dtype=object)
    if not (cfg.processed / "canopy_tiles.parquet").is_file():
        logger.info("no canopy_tiles.parquet; tree canopy stays synthetic")
        return fallback, synthetic
    if sampler is None:
        from outage.ingest.canopy import sample_canopy as sampler
    year = int(cfg.syn("circuits.canopy_year"))
    pct = np.asarray(
        sampler(
            cfg,
            circuits["lat"].to_numpy(dtype=float),
            circuits["lon"].to_numpy(dtype=float),
            year,
        ),
        dtype=float,
    )
    ok = np.isfinite(pct)
    canopy = np.where(ok, np.clip(pct / 100.0, 0.0, 1.0), fallback)
    labels = np.where(ok, f"NLCD {year}", "synthetic").astype(object)
    logger.info("REAL NLCD %d canopy for %d of %d circuits", year, int(ok.sum()), len(circuits))
    return canopy, labels


def run(cfg: Config) -> dict[str, Any]:
    """Write ``circuits.parquet``; skipped while it is newer than the canopy index (if any)."""
    out_path = cfg.processed / "circuits.parquet"
    canopy_index = cfg.processed / "canopy_tiles.parquet"
    if out_path.is_file() and (
        not canopy_index.is_file() or out_path.stat().st_mtime >= canopy_index.stat().st_mtime
    ):
        logger.info("synthetic circuits already exist at %s; skipping", out_path)
        return _summary(pd.read_parquet(out_path))

    tables = _load_inputs(cfg)
    counties = tables["counties"]
    tracts = tables["tracts"]
    names = dict(zip(counties["county_fips"], counties["county"], strict=True))
    dte = cfg.get("dte.counties")
    syn = cfg.syn("circuits")
    rng = np.random.default_rng(cfg.syn("seed"))

    totals = dte_customer_totals(dte, tables["county_customers"])
    frames: list[pd.DataFrame] = []
    for fips, total in totals.items():
        county_tracts = tracts[tracts["county_fips"] == fips]
        if county_tracts.empty:
            raise ValueError(f"no census tracts for DTE county {fips}")
        name = names.get(fips, str(dte[fips]["name"]))
        frames.append(build_county(rng, fips, name, total, county_tracts, tracts, syn))

    circuits = pd.concat(frames, ignore_index=True)
    canopy, source = real_canopy(cfg, circuits)
    circuits["tree_canopy_pct"] = canopy
    circuits["canopy_source"] = pd.Series(source, dtype="str")
    write_table(circuits, out_path, "circuits")
    summary = _summary(circuits)
    logger.info(
        "wrote %d synthetic circuits across %d DTE counties", summary["circuits"], len(totals)
    )
    return summary
