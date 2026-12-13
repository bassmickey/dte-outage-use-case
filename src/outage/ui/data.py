"""Cached loaders and small joins for the Streamlit pages. No page logic lives here.

Every table is read from ``data/app/`` (or the folder named by ``OUTAGE_APP_DIR``), where
``python -m outage app-data`` writes it. A missing file loads as an empty frame with the
contract's columns, so a page can show an empty state instead of failing.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from outage.config import REPO_ROOT
from outage.contracts import APP_FILES, APP_GEOJSON, APP_METRICS, CONTRACTS

APP_DIR_ENV = "OUTAGE_APP_DIR"
LOCAL_TZ = "America/Detroit"
MODELS = ("M4", "M5", "M5_cov50")
DEFAULT_MAX_HOURS = 168
EMPTY_GEOJSON: dict[str, Any] = {"type": "FeatureCollection", "features": []}
DAY_TABLES = ("app_counties", "app_county_daily")

_KIND_DTYPE = {
    "str": "object",
    "int": "int64",
    "float": "float64",
    "number": "float64",
    "bool01": "bool",
    "datetime_tz": "datetime64[ns, UTC]",
    "date": "datetime64[ns]",
}


def app_dir() -> Path:
    """The app data folder: ``OUTAGE_APP_DIR`` when set, else ``data/app`` in the repo."""
    env = os.environ.get(APP_DIR_ENV)
    return Path(env) if env else REPO_ROOT / "data" / "app"


def _empty(name: str) -> pd.DataFrame:
    """A zero-row frame with the contract's columns and dtypes."""
    return pd.DataFrame({c.name: pd.Series(dtype=_KIND_DTYPE[c.kind]) for c in CONTRACTS[name]})


@st.cache_data(show_spinner=False)
def _read_parquet(path: str, mtime_ns: int) -> pd.DataFrame:
    """Read one app table. ``mtime_ns`` is only part of the cache key (a rewritten file reloads)."""
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def _read_json(path: str, mtime_ns: int) -> Any:
    """Read one JSON file; ``mtime_ns`` is only part of the cache key."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_table(name: str) -> pd.DataFrame:
    """The app table for contract ``name`` (e.g. ``"app_counties"``); empty when missing."""
    path = app_dir() / APP_FILES[name]
    if not path.is_file():
        return _empty(name)
    return _read_parquet(str(path), path.stat().st_mtime_ns)


def load_metrics() -> dict[str, Any]:
    """The combined ``metrics.json``; an empty dict when it is missing."""
    path = app_dir() / APP_METRICS
    if not path.is_file():
        return {}
    return _read_json(str(path), path.stat().st_mtime_ns)


def load_geojson() -> dict[str, Any]:
    """The county GeoJSON; an empty FeatureCollection when it is missing."""
    path = app_dir() / APP_GEOJSON
    if not path.is_file():
        return dict(EMPTY_GEOJSON)
    return _read_json(str(path), path.stat().st_mtime_ns)


def has_data() -> bool:
    """True when the county tables exist, so the pages have something to show."""
    return all((app_dir() / APP_FILES[name]).is_file() for name in DAY_TABLES)


def county_names() -> dict[str, str]:
    """County FIPS -> county name."""
    counties = load_table("app_counties")
    return dict(zip(counties["county_fips"], counties["county"], strict=True))


def _utc(value: Any) -> pd.Timestamp:
    """A timestamp in UTC; a naive value is taken to be UTC already."""
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _naive_date(value: Any) -> pd.Timestamp:
    """A calendar day as a naive midnight; a tz-aware value keeps its local day."""
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def _hour_grid(start_ts: Any, end_ts: Any, max_hours: int | None) -> pd.DatetimeIndex:
    """Whole UTC hours in [start, end), starting at the hour that contains ``start``."""
    origin = _utc(start_ts).floor("h")
    hours = pd.date_range(origin, _utc(end_ts), freq="h", inclusive="left")
    return hours if max_hours is None else hours[:max_hours]


def _hour_positions(ts_hour: pd.Series, origin: pd.Timestamp) -> np.ndarray:
    """Whole hours from ``origin`` to each UTC timestamp (negative before it)."""
    hours_from_origin = (ts_hour - origin) / pd.Timedelta(hours=1)
    return np.floor(hours_from_origin.to_numpy(dtype=float)).astype(np.int64)


def _local_label(ts_hour: pd.Series) -> pd.Series:
    """Detroit wall-clock label, e.g. ``2024-07-15 14:00``."""
    return ts_hour.dt.tz_convert(LOCAL_TZ).dt.strftime("%Y-%m-%d %H:00")


def storm_hourly(start_ts: Any, end_ts: Any, max_hours: int = DEFAULT_MAX_HOURS) -> pd.DataFrame:
    """Every county x every UTC hour in [start, end), capped at ``max_hours`` hours.

    Hours without an outage row read as 0 customers. ``pct_out`` is customers out as a
    percentage of the county's customers.
    """
    counties = load_table("app_counties")
    hours = _hour_grid(start_ts, end_ts, max_hours)
    hourly = load_table("app_county_hourly")
    positions = _hour_positions(hourly["ts_hour"], _utc(start_ts).floor("h"))
    rows = pd.Index(counties["county_fips"]).get_indexer(hourly["county_fips"])
    keep = (rows >= 0) & (positions >= 0) & (positions < len(hours))
    grid = np.zeros((len(counties), len(hours)))
    grid[rows[keep], positions[keep]] = hourly["customers_out"].to_numpy(dtype=float)[keep]

    index = pd.MultiIndex.from_product(
        [counties["county_fips"], hours], names=["county_fips", "ts_hour"]
    )
    out = index.to_frame(index=False)
    values = grid.ravel()
    customers = np.repeat(counties["customers"].to_numpy(dtype=float), len(hours))
    out["customers_out"] = values
    out["pct_out"] = (
        np.divide(values, customers, out=np.zeros_like(values), where=customers > 0) * 100.0
    )
    out["ts_local"] = _local_label(out["ts_hour"])
    return out[["county_fips", "ts_hour", "ts_local", "customers_out", "pct_out"]]


def statewide_hourly(start_ts: Any, end_ts: Any) -> pd.DataFrame:
    """Statewide customers out per UTC hour in [start, end), summed over counties (zeros kept)."""
    hours = _hour_grid(start_ts, end_ts, None)
    hourly = load_table("app_county_hourly")
    positions = _hour_positions(hourly["ts_hour"], _utc(start_ts).floor("h"))
    keep = (positions >= 0) & (positions < len(hours))
    totals = np.bincount(
        positions[keep],
        weights=hourly["customers_out"].to_numpy(dtype=float)[keep],
        minlength=len(hours),
    )
    out = pd.DataFrame({"ts_hour": hours})
    out["ts_local"] = _local_label(out["ts_hour"])
    out["customers_out"] = totals.astype(float)
    return out[["ts_hour", "ts_local", "customers_out"]]


def day_predictions(date: Any) -> pd.DataFrame:
    """Every county's daily row for ``date`` (predictions included), with the county name."""
    day = _naive_date(date)
    daily = load_table("app_county_daily")
    rows = daily.loc[daily["date"] == day].copy()
    rows.insert(1, "county", rows["county_fips"].map(county_names()))
    return rows.reset_index(drop=True)


def circuit_day(date: Any, model: str) -> pd.DataFrame:
    """Every circuit for ``date`` with its risk and singles counts from ``model``.

    A circuit with no risk row for that day and model keeps NaN in the risk columns.
    """
    if model not in MODELS:
        raise ValueError(f"unknown circuit model {model!r}; expected one of {MODELS}")
    day = _naive_date(date)
    circuits = load_table("app_circuits")
    risk = load_table("app_circuit_risk")
    picked = risk.loc[
        (risk["date"] == day) & (risk["model"] == model),
        [
            "circuit_id",
            "risk",
            "driver_1",
            "driver_2",
            "driver_3",
            "n_singles",
            "n_hidden_singles",
        ],
    ]
    return circuits.merge(picked, on="circuit_id", how="left").reset_index(drop=True)


def ami_window(circuit_id: str, end_date: Any, days: int = 30) -> pd.DataFrame:
    """AMI rows for one circuit over the ``days`` days that end on ``end_date`` (inclusive)."""
    end = _naive_date(end_date)
    start = end - pd.Timedelta(days=days - 1)
    ami = load_table("app_ami")
    mask = (ami["circuit_id"] == circuit_id) & (ami["date"] >= start) & (ami["date"] <= end)
    return ami.loc[mask].sort_values("date").reset_index(drop=True)
