"""Synthetic circuit-condition records: trims, equipment, replacements and hidden condition truth.

SYNTHETIC DATA. This step runs :func:`outage.synthetic.condition.build` for the circuits in
``circuits.parquet`` and writes what a utility's work-management and asset systems would hold,
plus the generator's hidden state. Real inputs: each circuit's tree canopy (NLCD where
``canopy_source`` says so) and the ACS "year structure built" histogram of its census tract
(``tract_year_built.parquet``, a REAL proxy for when the area, and so its equipment, was built).
If that table is missing, install eras fall back to
``condition.equipment.fallback_median_year_built``.

Outputs in ``data/processed``:

* ``trim_events.parquet`` (contract ``trim_events``): every cycle and hot-spot trim from the burn-in
  start, so "last trim before D" always exists.
* ``equipment.parquet`` (``equipment``): one row per asset with its install date and subtype as of
  the burn-in start. ``equipment_events.parquet`` (``equipment_events``): later replacements.
  Features may use rows dated D-1 or earlier.
* HIDDEN, for the generator and evaluation only, never model features:
  ``equipment_hidden.parquet`` (per-asset frailty) and ``condition_hidden.parquet`` (per circuit-day
  from ``start_date`` to ``end_date``: true vegetation encroachment ``veg_encroach``,
  ``equip_log_hazard = log(hazard / H_ref)``, time-varying ``health`` and its static part
  ``health_static``).

The singles generator reads ``condition_hidden.parquet``; the feature step reads the three record
tables. The random stream is seeded from ``synthetic.yaml`` ``seed`` and a fixed salt, so the
records do not change when other synthetic steps draw more or fewer numbers.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from outage.config import Config
from outage.contracts import CONTRACTS, read_table, write_table
from outage.synthetic import condition

logger = logging.getLogger(__name__)

SEED_SALT = 7_301  # separates this step's random stream from the other synthetic steps
RECORD_FILES = {
    "trim_events": "trim_events.parquet",
    "equipment": "equipment.parquet",
    "equipment_events": "equipment_events.parquet",
    "equipment_hidden": "equipment_hidden.parquet",
    "condition_hidden": "condition_hidden.parquet",
}
PROFILE_DATE = "2023-01-01"  # date of the pole-age check against DTE's published fleet figures


def _year_built(cfg: Config) -> pd.DataFrame:
    path = cfg.processed / "tract_year_built.parquet"
    if path.is_file():
        return read_table(path, "tract_year_built")
    logger.warning("%s is missing; equipment eras use the configured fallback year", path)
    return pd.DataFrame(
        {col.name: pd.Series(dtype="float64") for col in CONTRACTS["tract_year_built"]}
    )


def _days_out(cfg: Config) -> pd.DatetimeIndex:
    return pd.date_range(str(cfg.syn("start_date")), str(cfg.syn("end_date")), freq="D").as_unit(
        "ns"
    )


def condition_frame(
    circuit_ids: np.ndarray,
    days: pd.DatetimeIndex,
    cond: condition.Condition,
    cfg_health: dict[str, Any],
) -> pd.DataFrame:
    """Long hidden table (circuit-major) of encroachment, log hazard ratio and health."""
    ratio = np.maximum(cond.hazard["total"] / np.float32(cond.H_ref), condition.MIN_HAZARD_RATIO)
    log_hazard = np.log(ratio).astype(np.float32)
    static = (
        cond.health
        + np.float32(cfg_health["veg_coef"]) * cond.E
        + np.float32(cfg_health["equip_coef"]) * log_hazard
    )

    def long(values: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(values.T).ravel().astype(np.float32)

    return pd.DataFrame(
        {
            "circuit_id": pd.Series(np.repeat(circuit_ids, len(days))).astype("str"),
            "date": pd.DatetimeIndex(np.tile(days.to_numpy(), len(circuit_ids))),
            "veg_encroach": long(cond.E),
            "equip_log_hazard": long(log_hazard),
            "health": long(cond.health),
            "health_static": long(static),
        }
    )


def fleet_profile(cond: condition.Condition, on_date: str = PROFILE_DATE) -> dict[str, float]:
    """Pole fleet age on ``on_date`` (mean, share over 50 years) for the calibration log."""
    state = condition.asset_state(cond.inventory, cond.events, on_date)
    poles = condition.age_profile(state, on_date).loc["pole"]
    return {
        "pole_age_mean": round(float(poles["mean_age_yrs"]), 1),
        "pole_share_over_50": round(float(poles["share_over_50"]), 3),
        "poles": int(poles["n"]),
    }


def _outputs(cfg: Config) -> list[Path]:
    return [cfg.processed / name for name in RECORD_FILES.values()]


def _is_current(cfg: Config) -> bool:
    outputs = _outputs(cfg)
    if not all(p.is_file() for p in outputs):
        return False
    inputs = [cfg.processed / "circuits.parquet", cfg.processed / "tract_year_built.parquet"]
    if cfg.synthetic_source is not None:
        inputs.append(cfg.synthetic_source)
    newest = max(p.stat().st_mtime for p in inputs if p.is_file())
    return min(p.stat().st_mtime for p in outputs) >= newest


def run(cfg: Config) -> dict[str, Any]:
    """Write the condition records and hidden truth; skip when they are newer than their inputs."""
    circuits_path = cfg.processed / "circuits.parquet"
    if not circuits_path.is_file():
        raise FileNotFoundError(f"{circuits_path} is missing; run `python -m outage synth` first")
    if _is_current(cfg):
        logger.info("synthetic condition records already up to date; skipping")
        return {"skipped": True}

    started = time.perf_counter()
    circuits = read_table(circuits_path, "circuits").sort_values("circuit_id")
    circuits = circuits.reset_index(drop=True)
    cfg_condition = cfg.syn("condition")
    days = _days_out(cfg)
    rng = np.random.default_rng([int(cfg.syn("seed")), SEED_SALT])
    cond = condition.build(rng, circuits, _year_built(cfg), cfg_condition, days)

    tables = {
        "trim_events": cond.trims,
        "equipment": cond.inventory,
        "equipment_events": cond.events,
        "equipment_hidden": cond.inventory_hidden,
        "condition_hidden": condition_frame(
            circuits["circuit_id"].to_numpy(dtype=object), days, cond, cfg_condition["health"]
        ),
    }
    for name, frame in tables.items():
        write_table(frame, cfg.processed / RECORD_FILES[name], name)

    summary: dict[str, Any] = {
        "skipped": False,
        "circuits": len(circuits),
        "trims": len(cond.trims),
        "assets": len(cond.inventory),
        "replacements": len(cond.events),
        "h_ref": cond.H_ref,
        **fleet_profile(cond),
        "seconds": round(time.perf_counter() - started, 1),
    }
    logger.info("synthetic condition records done: %s", summary)
    return summary
