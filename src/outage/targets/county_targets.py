"""County-level outage targets built from cleaned EAGLE-I 15-minute data.

Inputs (written by the ingest step): ``data/interim/eaglei_mi_<year>.parquet`` (one file per
year: ``fips_code``, ``customers_out``, ``ts``) and ``data/processed/county_customers.parquet``.
Outputs: ``county_hour.parquet`` and ``county_day.parquet`` in ``cfg.processed``.

Each EAGLE-I year is processed from its own file to bound memory. Daily aggregation uses local
America/Detroit calendar days. Known limitation: a year file ends at its own last snapshot, so
the last local day of each year misses the hours that fall into the next year's file (about
4 to 5 hours).

Cleaning rule (:func:`clean_15min`): EAGLE-I writes a row only when a county reports outages, so
an absent interval means zero customers out. A value above the county's customer count, or below
zero, is impossible and is treated as missing. A run of missing intervals no longer than
``eaglei.ffill_max_minutes`` (30 minutes, that is two intervals) that lies between two non-zero
observations is forward-filled; this bridges scraper dropouts. Every other missing interval is
zero, including a longer gap between two non-zero observations.

Singles proxy (:func:`singles_proxy`): counts 15-minute upward steps of
``targets.singles_delta_min`` to ``targets.singles_delta_max`` customers (1 to 25) per local day.
It approximates new single-customer outages. It undercounts when a new single and a restoration
land in the same interval, because their deltas offset each other inside one step.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from outage.config import Config
from outage.contracts import read_table, write_table

log = logging.getLogger(__name__)

HOURLY_FILE = "county_hour.parquet"
DAILY_FILE = "county_day.parquet"
CUSTOMERS_FILE = "county_customers.parquet"
MISSING_HINT = "run download-eaglei first"


def normalise_fips(counties: Iterable[str]) -> set[str]:
    """Return 5-character FIPS strings with leading zeros restored."""
    return {str(c).strip().zfill(5) for c in counties}


def outage_thresholds(customers: pd.DataFrame, cfg: Config) -> pd.Series:
    """Outage-day threshold per county: max(outage_min_customers, outage_min_pct * customers)."""
    min_customers = float(cfg.get("targets.outage_min_customers"))
    min_pct = float(cfg.get("targets.outage_min_pct"))
    capacity = customers.set_index("county_fips")["customers"].astype(float)
    return (capacity * min_pct).clip(lower=min_customers).rename("threshold")


def clean_15min(
    df: pd.DataFrame, customers: pd.DataFrame, ffill_max_minutes: float
) -> pd.DataFrame:
    """Put every county on one full 15-minute UTC grid and clean the outage counts.

    ``df`` holds interim EAGLE-I rows (``fips_code``, ``customers_out``, ``ts``). The grid spans
    the first to the last snapshot of ``df``, and every county in ``customers`` gets a row for
    each grid interval, so counties without any reported outage come back as all zeros. Rows
    for counties missing from ``customers`` are dropped.

    Cleaning, in order: impossible values (above the county's customer count, or negative)
    become missing; a run of at most ``ffill_max_minutes`` missing intervals between two
    non-zero observations is forward-filled from the value before it; every other missing
    interval becomes 0. Observed zeros stay zero.

    Returns a long table with ``county_fips``, ``ts`` (UTC, 15-minute steps) and
    ``customers_out`` (float).
    """
    if df.empty:
        raise ValueError("no EAGLE-I rows to clean")
    capacity = (
        customers.assign(county_fips=customers["county_fips"].astype(str))
        .drop_duplicates("county_fips")
        .set_index("county_fips")["customers"]
        .astype(float)
    )
    counties = capacity.index.sort_values()
    obs = pd.DataFrame(
        {
            "county_fips": df["fips_code"].astype(str),
            "ts": df["ts"].dt.floor("15min"),
            "value": df["customers_out"].astype(float),
        }
    )
    obs = obs[obs["county_fips"].isin(counties)]
    limit = obs["county_fips"].map(capacity)
    impossible = (obs["value"] > limit) | (obs["value"] < 0)
    obs = obs.assign(value=obs["value"].mask(impossible))
    wide = obs.groupby(["ts", "county_fips"])["value"].max().unstack("county_fips")

    start = df["ts"].min().floor("15min")
    end = df["ts"].max().floor("15min")
    grid = pd.date_range(start, end, freq="15min")
    wide = wide.reindex(index=grid, columns=counties).astype(float)

    values = wide.to_numpy()
    observed = ~np.isnan(values)
    positions = np.where(observed, np.arange(len(grid), dtype=float)[:, None], np.nan)
    pos_frame = pd.DataFrame(positions, index=grid, columns=counties)
    prev_pos = pos_frame.ffill().to_numpy()
    next_pos = pos_frame.bfill().to_numpy()
    prev_val = wide.ffill().to_numpy()
    next_val = wide.bfill().to_numpy()
    # Number of missing intervals in the run that contains each missing cell.
    missing_run = next_pos - prev_pos - 1
    max_gap = int(ffill_max_minutes // 15)
    bridge = ~observed & (missing_run <= max_gap) & (prev_val > 0) & (next_val > 0)
    cleaned = np.where(observed, values, 0.0)
    cleaned = np.where(bridge, prev_val, cleaned)

    return pd.DataFrame(
        {
            "county_fips": np.tile(counties.to_numpy(), len(grid)),
            "ts": grid.repeat(len(counties)),
            "customers_out": cleaned.ravel(),
        }
    )


def county_hour(clean: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    """Hourly maximum of the cleaned 15-minute counts, plus pct_out = customers_out / customers."""
    hourly = (
        clean.assign(ts_hour=clean["ts"].dt.floor("h"))
        .groupby(["county_fips", "ts_hour"], as_index=False)["customers_out"]
        .max()
    )
    capacity = customers.set_index("county_fips")["customers"].astype(float)
    denom = hourly["county_fips"].map(capacity)
    hourly["pct_out"] = (hourly["customers_out"] / denom).where(denom > 0)
    return hourly[["county_fips", "ts_hour", "customers_out", "pct_out"]]


def _local_day(ts: pd.Series, tz) -> pd.Series:
    """Naive local calendar date (local midnight, no tz) for each tz-aware timestamp."""
    return ts.dt.tz_convert(tz).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")


def singles_proxy(series_15min: pd.Series, lo: float, hi: float, tz) -> pd.Series:
    """Count upward 15-minute steps of ``lo`` to ``hi`` customers per local day.

    ``series_15min`` is one county's cleaned series indexed by tz-aware UTC timestamps. The delta
    of each interval is ``x(t) - x(t-1)``; deltas with ``lo <= delta <= hi`` are counted on the
    local day of ``t``. The first interval has no delta.

    This undercounts when a new single and a restoration land in the same interval: their deltas
    offset each other and neither is counted.

    Returns an integer Series indexed by naive local date (named ``date``).
    """
    series = series_15min.astype(float).sort_index()
    hits = series.diff().between(lo, hi).astype(int)
    counts = hits.groupby(series.index.tz_convert(tz).normalize().tz_localize(None)).sum()
    counts.index.name = "date"
    return counts.rename("singles_proxy")


def _county_days(
    clean: pd.DataFrame, hourly: pd.DataFrame, customers: pd.DataFrame, year: int, cfg: Config
) -> pd.DataFrame:
    """One row per county and local calendar date of ``year``, zeros where nothing happened."""
    tz = cfg.tz
    lo = float(cfg.get("targets.singles_delta_min"))
    hi = float(cfg.get("targets.singles_delta_max"))

    peak = (
        clean.assign(date=_local_day(clean["ts"], tz))
        .groupby(["county_fips", "date"])["customers_out"]
        .max()
        .rename("max_customers_out")
    )
    hours = (
        hourly.assign(date=_local_day(hourly["ts_hour"], tz))
        .groupby(["county_fips", "date"])["customers_out"]
        .sum()
        .rename("customer_hours")
    )
    singles = pd.concat(
        {
            fips: singles_proxy(group.set_index("ts")["customers_out"], lo, hi, tz)
            for fips, group in clean.groupby("county_fips")
        },
        names=["county_fips", "date"],
    )

    capacity = customers.set_index("county_fips")["customers"].astype(float)
    dates = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D").as_unit("ns")
    index = pd.MultiIndex.from_product(
        [capacity.index.sort_values(), dates], names=["county_fips", "date"]
    )
    table = pd.concat([peak, hours, singles], axis=1).reindex(index).fillna(0).reset_index()
    thresholds = outage_thresholds(customers, cfg)
    table["threshold"] = table["county_fips"].map(thresholds)
    table["customers"] = table["county_fips"].map(capacity)
    table["y_outage_day"] = (table["max_customers_out"] >= table["threshold"]).astype(int)
    table["singles_proxy"] = table["singles_proxy"].astype(int)
    return table[
        [
            "county_fips",
            "date",
            "y_outage_day",
            "customer_hours",
            "singles_proxy",
            "max_customers_out",
            "customers",
            "threshold",
        ]
    ]


def _summary(daily: pd.DataFrame) -> dict:
    return {
        "county_days": int(len(daily)),
        "outage_days": int(daily["y_outage_day"].sum()),
        "years": sorted({int(y) for y in daily["date"].dt.year}),
    }


def _is_current(outputs: list[Path], inputs: list[Path], expected_counties) -> bool:
    """True when both outputs exist, are newer than every input, and cover every county."""
    if not all(p.is_file() for p in outputs):
        return False
    newest_input = max(p.stat().st_mtime for p in inputs)
    oldest_output = min(p.stat().st_mtime for p in outputs)
    if oldest_output <= newest_input:
        return False
    covered = set(pd.read_parquet(outputs[1], columns=["county_fips"])["county_fips"])
    return covered == set(expected_counties)


def run(cfg: Config, counties: Iterable[str] | None = None) -> dict:
    """Build ``county_hour.parquet`` and ``county_day.parquet`` for every covered EAGLE-I year.

    ``counties`` restricts the build to a list of FIPS codes. A restricted run always rebuilds
    and overwrites both outputs with that subset, so rerun without ``counties`` to restore the
    full set. Without ``counties`` the step is skipped when both outputs already cover every
    county and are newer than all inputs.

    Returns ``{"county_days": n, "outage_days": n, "years": [...]}``.
    """
    files = sorted(cfg.interim.glob("eaglei_mi_*.parquet"))
    customers_path = cfg.processed / CUSTOMERS_FILE
    if not files:
        raise FileNotFoundError(f"no EAGLE-I year files in {cfg.interim}; {MISSING_HINT}")
    if not customers_path.is_file():
        raise FileNotFoundError(f"{customers_path} is missing; {MISSING_HINT}")

    hour_path = cfg.processed / HOURLY_FILE
    day_path = cfg.processed / DAILY_FILE
    customers = read_table(customers_path, "county_customers")
    if counties is not None:
        customers = customers[customers["county_fips"].isin(normalise_fips(counties))]
    elif _is_current([hour_path, day_path], [*files, customers_path], customers["county_fips"]):
        log.info("county targets are up to date; skipping rebuild")
        return _summary(pd.read_parquet(day_path, columns=["date", "y_outage_day"]))

    ffill_minutes = float(cfg.get("eaglei.ffill_max_minutes"))
    hour_parts: list[pd.DataFrame] = []
    day_parts: list[pd.DataFrame] = []
    for path in files:
        year = int(path.stem.rsplit("_", 1)[1])
        clean = clean_15min(read_table(path, "eaglei_mi"), customers, ffill_minutes)
        hourly = county_hour(clean, customers)
        hour_parts.append(hourly)
        day_parts.append(_county_days(clean, hourly, customers, year, cfg))
        log.info("county targets %d: %d county-hour rows", year, len(hourly))

    county_hour_df = pd.concat(hour_parts, ignore_index=True)
    county_day_df = pd.concat(day_parts, ignore_index=True)
    write_table(county_hour_df, hour_path, "county_hour")
    write_table(county_day_df, day_path, "county_day")
    summary = _summary(county_day_df)
    log.info("county targets written: %s", summary)
    return summary
