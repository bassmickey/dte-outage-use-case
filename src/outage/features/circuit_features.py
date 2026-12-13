"""Circuit-day feature table for the circuit models M4 (no AMI) and M5 (with AMI).

SYNTHETIC LAYER: circuits, singles and AMI signals are invented by ``outage.synthetic`` (only
the county weather and the county model outputs are real). Everything here is illustrative.

Output: ``data/processed/circuit_day.parquet``, one row per circuit x local date. A circuit only
gets rows for the dates its county has both ``county_features`` and ``county_predictions``
(scenario ``B_day_ahead``), between Jan 1 of the first training year and Dec 31 of the last test
year (about 2.9 million rows with the default settings, so numeric columns are float32 and the
ids are categorical).

Leakage rules (the forecast for day D is issued about 14:00 UTC on D-1):

* Target: ``y_single`` = at least one single on local day D (``n_singles`` and
  ``n_hidden_singles`` are the counts; singles behind a multiple-outage event are "hidden").
* Day-ahead weather is the county's ``fc1_`` forecast (latest NBS run at or before 13:00 UTC on
  D-1). The county model outputs ``m1_prob`` and ``m2_customer_hours`` are out-of-sample: training
  years were cross-fitted and test years scored by the model fit on the training years.
* Circuit singles history and every AMI feature use windows that END at D-2, because D-1 is not
  complete when the forecast is issued. A single on D-1 never reaches the features of D.
* Hidden ground truth (``health``, ``incipient_active``, ``detectable``, and the generator flag
  ``incipient_at_single``) is never read here and never a feature. ``circuits_hidden.parquet`` and
  ``incipient_hidden.parquet`` are not opened.
* Storm Events are never features.

AMI rules: only circuits with ``has_ami == 1`` carry AMI features (others are NaN). Missing
meter-days (NaN rows or absent rows) are skipped by the sums and counted by ``ami_missing_7d``.
A "stuck" day repeats all six readings of the previous day exactly (``ami_stuck_7d``).

Circuit condition (``CONDITION_FEATURES``, SYNTHETIC records; REAL canopy where NLCD exists).
Everything below is known by the END of D-1, because a trim or an equipment replacement is on
the books the day after it is dated. A record dated D or later never reaches day D:

* ``years_since_trim``: years since the last CYCLE trim dated <= D-1 (hot-spot trims ignored;
  NaN before a circuit's first cycle trim). ``trim_overdue_yrs`` = ``max(0, years_since_trim -
  target_cycle_years)``, the published 5-year cycle.
* ``veg_encroach_est``: vegetation regrowth a utility could compute (0..1, 1 = contact) from the
  published trim dates, canopy and regrowth parameters only, with no hidden growth factor
  (``outage.synthetic.condition.encroachment_estimate``, state at the start of D).
  ``veg_wind_exposure`` = ``veg_encroach_est x leaf_on x fc1 gust``.
* Equipment ages: the asset inventory is rolled forward with the replacement events dated up to
  the day BEFORE the first of D's month (``asset_state``), once per month; ages are then measured
  at D in years. Events between the month start and D-1 are therefore ignored until next month,
  which is conservative and leakage-safe. ``pole_age_mean``, ``pole_age_p90``,
  ``share_poles_over_60``, ``transformer_age_mean``, ``porcelain_cutout_share``,
  ``sic_arrester_share``, ``covered_conductor_share``; circuits with no asset of a type get NaN.
* ``replacements_365d``: equipment replacement events dated in [D-365, D-1].

``veg_encroach``, ``equip_log_hazard``, ``health_static``, ``frailty``, ``growth_factor`` and the
expected-rate columns are generator ground truth (``HIDDEN_COLUMNS``), never read here.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from outage.config import Config, ConfigError
from outage.contracts import read_table, write_table
from outage.features.county_features import weather_columns
from outage.synthetic.circuits import with_ami_coverage
from outage.synthetic.condition import (
    DAYS_PER_YEAR,
    asset_state,
    encroachment_estimate,
    years_since_last_cycle_trim,
)

logger = logging.getLogger(__name__)

OUT_FILE = "circuit_day.parquet"
SCENARIO = "B_day_ahead"
END_LAG = 2  # windows end at D-2
HISTORY_DAYS = (30, 365)
AMI_WINDOWS = (3, 7)
SLOPE_DAYS = 7
EXPOSURE_FLOOR = 1e-3  # miles of overhead line, keeps log() finite

# input file -> CLI step that creates it
INPUTS = {
    "circuits.parquet": "python -m outage synth",
    "singles.parquet": "python -m outage synth",
    "ami_daily.parquet": "python -m outage synth",
    "trim_events.parquet": "python -m outage synth",
    "equipment.parquet": "python -m outage synth",
    "equipment_events.parquet": "python -m outage synth",
    "county_features.parquet": "python -m outage train-county",
    "county_predictions.parquet": "python -m outage train-county",
}
# input files validated against a contract when read
INPUT_CONTRACTS = {
    "trim_events.parquet": "trim_events",
    "equipment.parquet": "equipment",
    "equipment_events.parquet": "equipment_events",
}

AMI_RAW = (
    "momentary_count",
    "sag_count",
    "last_gasp_restore_pairs",
    "voltage_std_pu",
    "incipient_signature_count",
    "pct_meters_reporting",
)
AMI_SUM_SIGNALS = (
    "momentary_count",
    "sag_count",
    "last_gasp_restore_pairs",
    "incipient_signature_count",
)
AMI_SLOPE_SIGNALS = ("sag_count", "incipient_signature_count")

ID_COLUMNS = ("circuit_id", "county_fips", "date")
TARGET_COLUMNS = ("y_single", "n_singles", "n_hidden_singles")
FLAG_COLUMNS = ("has_ami",)  # carried in the table for masking; never a model feature
HIDDEN_COLUMNS = frozenset(
    {
        "health",
        "incipient_active",
        "incipient_at_single",
        "detectable",
        "veg_encroach",
        "equip_log_hazard",
        "health_static",
        "frailty",
        "growth_factor",
        "rate_observed",
        "rate_dayahead",
    }
)

STATIC_FEATURES = [
    "length_mi",
    "pct_overhead",
    "tree_canopy_pct",
    "n_customers",
    "voltage_kv",
    "rural",
    "leaf_canopy",
    "exposure",
]
WEATHER_FEATURES = weather_columns("fc1")
SEASON_FEATURES = ["leaf_on", "doy_sin", "doy_cos"]
COUNTY_MODEL_FEATURES = ["m1_prob", "m2_customer_hours"]
HISTORY_FEATURES = [f"singles_{d}d" for d in HISTORY_DAYS]
AMI_FEATURES = [
    *(f"{s}_{w}d" for s in AMI_SUM_SIGNALS for w in AMI_WINDOWS),
    "voltage_std_pu_7d",
    *(f"{s}_slope_7d" for s in AMI_SLOPE_SIGNALS),
    "ami_missing_7d",
    "ami_stuck_7d",
]

GUST_COLUMN = "fc1_gust_max_mph"
CONDITION_FEATURES = [
    "years_since_trim",
    "trim_overdue_yrs",
    "veg_encroach_est",
    "veg_wind_exposure",
    "pole_age_mean",
    "pole_age_p90",
    "share_poles_over_60",
    "transformer_age_mean",
    "porcelain_cutout_share",
    "sic_arrester_share",
    "covered_conductor_share",
    "replacements_365d",
]

M4_BASE_FEATURES = [
    *STATIC_FEATURES,
    *WEATHER_FEATURES,
    *SEASON_FEATURES,
    *COUNTY_MODEL_FEATURES,
    *HISTORY_FEATURES,
]
M4_FEATURES = [*M4_BASE_FEATURES, *CONDITION_FEATURES]
M5_BASE_FEATURES = [*M4_BASE_FEATURES, *AMI_FEATURES]
M5_FEATURES = [*M4_FEATURES, *AMI_FEATURES]

POLE_OLD_YEARS = 60.0
POLE_P90_LOW_QUANTILE = 0.1  # p90 of age = D - 10th percentile of install date
REPLACEMENT_WINDOW_DAYS = 365
_DAY_ORIGIN = np.datetime64("1800-01-01")  # offsets stay positive for any plausible install date
_KEY_STRIDE = 1.0e7  # separates circuits in the combined (circuit, install day) sort key

_CIRCUIT_COLUMNS = (
    "circuit_id",
    "county_fips",
    "length_mi",
    "pct_overhead",
    "tree_canopy_pct",
    "n_customers",
    "voltage_kv",
    "rural",
    "has_ami",
)
_SINGLES_COLUMNS = ("circuit_id", "date", "hidden_behind_multiple")
_AMI_COLUMNS = ("circuit_id", "date", *AMI_RAW)
_TRIM_COLUMNS = ("circuit_id", "trim_date", "kind")
_EQUIPMENT_COLUMNS = ("asset_id", "circuit_id", "asset_type", "subtype", "install_date")
_EVENT_COLUMNS = ("event_date", "circuit_id", "asset_id", "asset_type", "new_subtype")
_COUNTY_COLUMNS = ("county_fips", "date", *WEATHER_FEATURES, *SEASON_FEATURES)
_PRED_COLUMNS = ("county_fips", "date", "scenario", "p_outage", "customer_hours_pred")


# ----------------------------------------------------------------------------- helpers


def _check_columns(df: pd.DataFrame, columns: tuple[str, ...], name: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns {missing}")


def _day_index(dates: pd.Series, start: pd.Timestamp) -> np.ndarray:
    """Integer day offset of each (naive local) date from ``start``."""
    return (pd.to_datetime(dates) - start).dt.days.to_numpy()


def _cumulative(values: np.ndarray) -> np.ndarray:
    """Cumulative sum down the day axis with a leading zero row (float64)."""
    out = np.zeros((values.shape[0] + 1, values.shape[1]), dtype=np.float64)
    np.cumsum(values, axis=0, dtype=np.float64, out=out[1:])
    return out


def _bounds(n_days: int, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative-sum row bounds ``(lo, hi)`` of the window [D-END_LAG-window+1, D-END_LAG]."""
    day = np.arange(n_days)
    hi = np.clip(day - END_LAG + 1, 0, n_days)
    lo = np.clip(day - END_LAG - window + 1, 0, n_days)
    return lo, hi


def _window_sum(cum: np.ndarray, window: int) -> np.ndarray:
    """Per-day sum over the trailing window ending at D-2, shape ``(n_days, n_circuits)``."""
    lo, hi = _bounds(cum.shape[0] - 1, window)
    return cum[hi] - cum[lo]


def _count_grid(di: np.ndarray, ci: np.ndarray, n_days: int, n_circuits: int) -> np.ndarray:
    """Number of events per (day, circuit) from index arrays; out-of-grid events are dropped."""
    ok = (di >= 0) & (di < n_days) & (ci >= 0)
    flat = di[ok] * n_circuits + ci[ok]
    counts = np.bincount(flat, minlength=n_days * n_circuits)
    return counts.reshape(n_days, n_circuits).astype(np.float64)


def _ami_grid(
    ami: pd.DataFrame, circuit_pos: pd.Index, start: pd.Timestamp, n_days: int
) -> dict[str, np.ndarray]:
    """Raw AMI readings as ``(n_days, n_circuits)`` float32 grids; absent days stay NaN."""
    di = _day_index(ami["date"], start)
    ci = circuit_pos.get_indexer(ami["circuit_id"])
    ok = (di >= 0) & (di < n_days) & (ci >= 0)
    grids: dict[str, np.ndarray] = {}
    for name in AMI_RAW:
        grid = np.full((n_days, len(circuit_pos)), np.nan, dtype=np.float32)
        grid[di[ok], ci[ok]] = ami[name].to_numpy(dtype=np.float32)[ok]
        grids[name] = grid
    return grids


def _signal_stats(grid: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """NaN-aware window sum and count of valid days for one AMI reading grid."""
    valid = ~np.isnan(grid)
    filled = np.where(valid, grid, 0.0)
    return _window_sum(_cumulative(filled), window), _window_sum(_cumulative(valid), window)


def _slope(grid: np.ndarray, window: int) -> np.ndarray:
    """Least-squares slope per day over the trailing window (NaN-aware, NaN if < 2 valid days)."""
    n_days = grid.shape[0]
    valid = ~np.isnan(grid)
    filled = np.where(valid, grid, 0.0).astype(np.float64)
    t = (np.arange(n_days, dtype=np.float64) - n_days / 2.0)[:, None]
    n = _window_sum(_cumulative(valid), window)
    sx = _window_sum(_cumulative(t * valid), window)
    sxx = _window_sum(_cumulative(t * t * valid), window)
    sy = _window_sum(_cumulative(filled), window)
    sxy = _window_sum(_cumulative(t * filled), window)
    denom = n * sxx - sx * sx
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = (n * sxy - sx * sy) / denom
    return np.where((n >= 2) & (denom > 0.5), slope, np.nan)


def ami_feature_grids(
    ami: pd.DataFrame, circuit_ids: pd.Index, start: pd.Timestamp, n_days: int
) -> dict[str, np.ndarray]:
    """AMI features on the full ``(n_days, n_circuits)`` grid, windows ending at D-2.

    Sums and the 7-day voltage mean are NaN-aware and NaN when the whole window is missing.
    ``ami_missing_7d`` is the share of window days with no reading (absent or all-NaN rows);
    ``ami_stuck_7d`` counts window days whose six readings equal the previous day's exactly.
    """
    grids = _ami_grid(ami, circuit_ids, start, n_days)
    long = max(AMI_WINDOWS)
    out: dict[str, np.ndarray] = {}
    for signal in AMI_SUM_SIGNALS:
        for window in AMI_WINDOWS:
            total, count = _signal_stats(grids[signal], window)
            out[f"{signal}_{window}d"] = np.where(count > 0, total, np.nan)
    total, count = _signal_stats(grids["voltage_std_pu"], long)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[f"voltage_std_pu_{long}d"] = np.where(count > 0, total / count, np.nan)
    for signal in AMI_SLOPE_SIGNALS:
        out[f"{signal}_slope_{SLOPE_DAYS}d"] = _slope(grids[signal], SLOPE_DAYS)

    missing = np.all([np.isnan(g) for g in grids.values()], axis=0)
    lo, hi = _bounds(n_days, long)
    in_window = (hi - lo)[:, None].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = _window_sum(_cumulative(missing), long) / in_window
    out["ami_missing_7d"] = np.where(in_window > 0, share, np.nan)

    same = np.ones((n_days, len(circuit_ids)), dtype=bool)
    for grid in grids.values():
        same[1:] &= grid[1:] == grid[:-1]  # NaN never equals NaN, so missing days are not stuck
    same[0] = False
    out["ami_stuck_7d"] = _window_sum(_cumulative(same), long)
    return {name: arr.astype(np.float32) for name, arr in out.items()}


def history_grids(singles_count: np.ndarray) -> dict[str, np.ndarray]:
    """Trailing singles counts over ``HISTORY_DAYS`` windows ending at D-2."""
    cum = _cumulative(singles_count)
    return {f"singles_{d}d": _window_sum(cum, d).astype(np.float32) for d in HISTORY_DAYS}


# ----------------------------------------------------------------------------- condition


def _offsets(dates: Any) -> np.ndarray:
    """Whole-day offsets of dates (any datetime-like) from ``_DAY_ORIGIN``, as float64."""
    days = pd.to_datetime(pd.Series(dates)).to_numpy().astype("datetime64[D]")
    return (days - _DAY_ORIGIN).astype(np.float64)


def replacement_grid(
    events: pd.DataFrame, circuit_ids: pd.Index, start: pd.Timestamp, n_days: int
) -> np.ndarray:
    """Events dated in [D-365, D-1] per (day, circuit) for the days ``start`` .. ``start+n_days-1``.

    Exact for every day: a cumulative sum over a grid that begins 365 days before ``start``.
    Events outside the grid or for unknown circuits are ignored.
    """
    origin = start - pd.Timedelta(days=REPLACEMENT_WINDOW_DAYS)
    total = n_days + REPLACEMENT_WINDOW_DAYS
    di = _day_index(events["event_date"], origin)
    ci = circuit_ids.get_indexer(events["circuit_id"])
    cum = _cumulative(_count_grid(di, ci, total, len(circuit_ids)))
    return cum[REPLACEMENT_WINDOW_DAYS : REPLACEMENT_WINDOW_DAYS + n_days] - cum[:n_days]


def _age_summary(
    state: pd.DataFrame, asset_type: str, circuit_ids: pd.Index
) -> dict[str, np.ndarray]:
    """Per-circuit install-date summary of one asset type (offsets in days; NaN if none).

    ``keys`` and ``starts`` let the caller count assets older than a threshold on any day.
    """
    n = len(circuit_ids)
    sub = state.loc[state["asset_type"] == asset_type]
    ci = circuit_ids.get_indexer(sub["circuit_id"])
    inst = _offsets(sub["install_date"])
    known = ci >= 0
    ci, inst = ci[known], inst[known]
    order = np.lexsort((inst, ci))
    ci, inst = ci[order], inst[order]
    counts = np.bincount(ci, minlength=n)
    starts = np.cumsum(counts) - counts
    has = counts > 0
    mean = np.full(n, np.nan)
    low = np.full(n, np.nan)
    if has.any():
        mean[has] = np.bincount(ci, weights=inst, minlength=n)[has] / counts[has]
        pos = POLE_P90_LOW_QUANTILE * (counts[has] - 1)
        lo = np.floor(pos).astype(np.int64)
        frac = pos - lo
        base = starts[has]
        upper = np.minimum(lo + 1, counts[has] - 1)  # stays inside the circuit's own assets
        low[has] = inst[base + lo] * (1.0 - frac) + inst[base + upper] * frac
    return {
        "counts": counts.astype(np.float64),
        "mean": mean,
        "low_quantile": low,
        "keys": ci * _KEY_STRIDE + inst,
        "starts": starts,
    }


def _share(state: pd.DataFrame, asset_type: str, subtype: str, circuit_ids: pd.Index) -> np.ndarray:
    """Share of ``asset_type`` assets with ``subtype`` per circuit (NaN where none exist)."""
    sub = state.loc[state["asset_type"] == asset_type]
    ci = circuit_ids.get_indexer(sub["circuit_id"])
    known = ci >= 0
    hit = (sub["subtype"].to_numpy() == subtype)[known]
    total = np.bincount(ci[known], minlength=len(circuit_ids)).astype(np.float64)
    part = np.bincount(ci[known][hit], minlength=len(circuit_ids)).astype(np.float64)
    return np.where(total > 0, part / np.maximum(total, 1.0), np.nan)


def equipment_grids(
    inventory: pd.DataFrame,
    events: pd.DataFrame,
    circuit_ids: pd.Index,
    start: pd.Timestamp,
    n_days: int,
) -> dict[str, np.ndarray]:
    """Equipment age and share features on the ``(n_days, n_circuits)`` grid (float32).

    For each calendar month the inventory is rolled forward with the events dated up to the day
    BEFORE the month's first day (``asset_state``); ages are measured at each day D of the month.
    """
    n_circuits = len(circuit_ids)
    names = (
        "pole_age_mean",
        "pole_age_p90",
        "share_poles_over_60",
        "transformer_age_mean",
        "porcelain_cutout_share",
        "sic_arrester_share",
        "covered_conductor_share",
    )
    out = {name: np.full((n_days, n_circuits), np.nan, dtype=np.float32) for name in names}
    days = pd.date_range(start, periods=n_days)
    centers = np.arange(n_circuits) * _KEY_STRIDE
    old_days = POLE_OLD_YEARS * DAYS_PER_YEAR
    for month, index in pd.Series(np.arange(n_days)).groupby(
        [days.year.to_numpy(), days.month.to_numpy()]
    ):
        first = pd.Timestamp(year=month[0], month=month[1], day=1)
        state = asset_state(inventory, events, first - pd.Timedelta(days=1))
        poles = _age_summary(state, "pole", circuit_ids)
        xfmr = _age_summary(state, "transformer", circuit_ids)
        shares = {
            "porcelain_cutout_share": _share(state, "cutout", "porcelain", circuit_ids),
            "sic_arrester_share": _share(state, "arrester", "sic", circuit_ids),
            "covered_conductor_share": _share(state, "conductor", "covered", circuit_ids),
        }
        rows = index.to_numpy()
        day_off = _offsets(days[rows])
        has_poles = poles["counts"] > 0
        for row, d in zip(rows, day_off, strict=True):
            out["pole_age_mean"][row] = (d - poles["mean"]) / DAYS_PER_YEAR
            out["pole_age_p90"][row] = (d - poles["low_quantile"]) / DAYS_PER_YEAR
            below = np.searchsorted(poles["keys"], centers + (d - old_days), side="left")
            count = below - poles["starts"]
            out["share_poles_over_60"][row] = np.where(
                has_poles, count / np.maximum(poles["counts"], 1.0), np.nan
            )
            out["transformer_age_mean"][row] = (d - xfmr["mean"]) / DAYS_PER_YEAR
            for name, share in shares.items():
                out[name][row] = share
    return out


def condition_grids(
    circuits: pd.DataFrame,
    trims: pd.DataFrame,
    equipment: pd.DataFrame,
    equipment_events: pd.DataFrame,
    cfg_condition: dict[str, Any],
    start: pd.Timestamp,
    n_days: int,
) -> dict[str, np.ndarray]:
    """Circuit-condition grids known by the end of D-1 (``veg_wind_exposure`` is added later).

    ``circuits`` rows define the column order. ``cfg_condition`` is ``synthetic.condition``.
    """
    circuit_ids = pd.Index(circuits["circuit_id"])
    burn_in = pd.Timestamp(cfg_condition["burn_in_start"])
    if start < burn_in:
        raise ValueError(f"grid start {start.date()} is before condition.burn_in_start")
    days = pd.date_range(start, periods=n_days)
    since = years_since_last_cycle_trim(trims, circuit_ids, days)
    target = float(cfg_condition["trim"]["target_cycle_years"])
    canopy = pd.Series(circuits["tree_canopy_pct"].to_numpy(dtype=float), index=circuit_ids)
    estimate = encroachment_estimate(
        trims,
        canopy,
        pd.date_range(burn_in, days[-1]),
        cfg_condition["vegetation"],
        float(cfg_condition["trim"]["hotspot_reset_fraction"]),
    )
    first = (start - burn_in).days
    grids = {
        "years_since_trim": since,
        "trim_overdue_yrs": np.maximum(since - np.float32(target), np.float32(0.0)),
        "veg_encroach_est": estimate[first : first + n_days],
        **equipment_grids(equipment, equipment_events, circuit_ids, start, n_days),
        "replacements_365d": replacement_grid(equipment_events, circuit_ids, start, n_days),
    }
    return {name: grid.astype(np.float32) for name, grid in grids.items()}


def _county_day(county: pd.DataFrame, preds: pd.DataFrame, start: Any, end: Any) -> pd.DataFrame:
    """County weather joined with the stacked M1/M2 outputs for the B_day_ahead scenario."""
    _check_columns(county, _COUNTY_COLUMNS, "county_features")
    _check_columns(preds, _PRED_COLUMNS, "county_predictions")
    preds = preds.loc[preds["scenario"] == SCENARIO]
    if preds.empty:
        raise ValueError(f"county_predictions has no rows for scenario {SCENARIO!r}")
    weather = county.loc[:, list(_COUNTY_COLUMNS)].copy()
    keys = ["county_fips", "date"]
    for name in (*WEATHER_FEATURES, *SEASON_FEATURES):
        weather[name] = weather[name].astype(np.float32)
    stacked = pd.DataFrame(
        {
            "county_fips": preds["county_fips"],
            "date": preds["date"],
            "m1_prob": preds["p_outage"].astype(np.float32),
            "m2_customer_hours": preds["customer_hours_pred"].astype(np.float32),
        }
    )
    for frame, label in ((weather, "county_features"), (stacked, "county_predictions")):
        if frame.duplicated(keys).any():
            raise ValueError(f"{label} has duplicate (county_fips, date) rows")
    joined = weather.merge(stacked, on=keys, how="inner", validate="one_to_one")
    in_range = (joined["date"] >= start) & (joined["date"] <= end)
    return joined.loc[in_range]


def build_circuit_day(
    circuits: pd.DataFrame,
    singles: pd.DataFrame,
    ami: pd.DataFrame,
    county: pd.DataFrame,
    preds: pd.DataFrame,
    start: Any,
    end: Any,
    trims: pd.DataFrame,
    equipment: pd.DataFrame,
    equipment_events: pd.DataFrame,
    cfg_condition: dict[str, Any],
) -> pd.DataFrame:
    """Assemble the circuit x day table (SYNTHETIC circuits, singles, AMI and condition records).

    ``start`` and ``end`` are the first and last local dates of the calendar grid. History and
    AMI windows are computed on the full calendar grid and truncated at ``start`` (the first
    days of the grid therefore see shorter windows). ``cfg_condition`` is ``synthetic.condition``;
    ``start`` must not precede its ``burn_in_start``.
    """
    _check_columns(circuits, _CIRCUIT_COLUMNS, "circuits")
    _check_columns(singles, _SINGLES_COLUMNS, "singles")
    _check_columns(ami, _AMI_COLUMNS, "ami_daily")
    _check_columns(trims, _TRIM_COLUMNS, "trim_events")
    _check_columns(equipment, _EQUIPMENT_COLUMNS, "equipment")
    _check_columns(equipment_events, _EVENT_COLUMNS, "equipment_events")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    circuits = circuits.reset_index(drop=True)
    if circuits["circuit_id"].duplicated().any():
        raise ValueError("circuits has duplicate circuit_id values")
    circuit_ids = pd.Index(circuits["circuit_id"])
    n_days = (end - start).days + 1
    n_circuits = len(circuits)

    di_s = _day_index(singles["date"], start)
    ci_s = circuit_ids.get_indexer(singles["circuit_id"])
    n_singles = _count_grid(di_s, ci_s, n_days, n_circuits)
    hidden = singles["hidden_behind_multiple"].to_numpy() == 1
    n_hidden = _count_grid(di_s[hidden], ci_s[hidden], n_days, n_circuits)
    history = history_grids(n_singles)
    ami_grids = ami_feature_grids(ami, circuit_ids, start, n_days)
    condition = condition_grids(
        circuits, trims, equipment, equipment_events, cfg_condition, start, n_days
    )

    county_day = _county_day(county, preds, start, end)
    static = circuits.loc[:, list(_CIRCUIT_COLUMNS)].copy()
    static["ci"] = np.arange(n_circuits)
    base = static.merge(county_day, on="county_fips", how="inner")
    if base.empty:
        raise ValueError("no circuit-day rows: circuits and county tables share no county/date")
    base = base.sort_values(["ci", "date"], kind="stable").reset_index(drop=True)
    di = _day_index(base["date"], start)
    ci = base["ci"].to_numpy()

    def take(grid: np.ndarray) -> np.ndarray:
        return grid[di, ci].astype(np.float32)

    has_ami = base["has_ami"].to_numpy() == 1
    columns: dict[str, Any] = {
        "circuit_id": pd.Categorical.from_codes(ci, categories=circuit_ids.tolist()),
        "county_fips": base["county_fips"].astype("category"),
        "date": base["date"],
        "has_ami": has_ami.astype(np.int8),
    }
    count = take(n_singles)
    columns["y_single"] = (count > 0).astype(np.int8)
    columns["n_singles"] = count
    columns["n_hidden_singles"] = take(n_hidden)
    for name in ("length_mi", "pct_overhead", "tree_canopy_pct", "n_customers", "voltage_kv"):
        columns[name] = base[name].to_numpy(dtype=np.float32)
    columns["rural"] = base["rural"].to_numpy(dtype=np.float32)
    for name in (*WEATHER_FEATURES, *SEASON_FEATURES, *COUNTY_MODEL_FEATURES):
        columns[name] = base[name].to_numpy(dtype=np.float32)
    columns["leaf_canopy"] = columns["leaf_on"] * columns["tree_canopy_pct"]
    overhead_mi = columns["length_mi"].astype(np.float64) * columns["pct_overhead"]
    columns["exposure"] = np.log(np.maximum(overhead_mi, EXPOSURE_FLOOR)).astype(np.float32)
    for name, grid in history.items():
        columns[name] = take(grid)
    for name, grid in condition.items():
        columns[name] = take(grid)
    columns["veg_wind_exposure"] = (
        columns["veg_encroach_est"] * columns["leaf_on"] * columns[GUST_COLUMN]
    )
    for name, grid in ami_grids.items():
        values = take(grid)
        values[~has_ami] = np.nan  # circuits without AMI have no AMI features
        columns[name] = values
    ordered = [*ID_COLUMNS, *FLAG_COLUMNS, *TARGET_COLUMNS, *M5_FEATURES]
    return pd.DataFrame({name: columns[name] for name in ordered})


def mask_ami(df: pd.DataFrame, circuits: pd.DataFrame, coverage: float, seed: int) -> pd.DataFrame:
    """Copy of ``df`` with AMI features set to NaN for circuits without AMI at ``coverage``.

    Circuits are chosen by ``with_ami_coverage(circuits, coverage, seed)``; circuits that are
    not chosen lose their AMI features (circuits that never had AMI are already NaN). Used for
    the 50% partial-deployment run of M5. SYNTHETIC: the circuits are generated.
    """
    covered = with_ami_coverage(circuits, coverage, seed)
    keep = set(covered.loc[covered["has_ami"] == 1, "circuit_id"])
    drop = ~df["circuit_id"].isin(keep).to_numpy()
    out = df.copy(deep=False)
    for name in AMI_FEATURES:
        out[name] = df[name].mask(drop)
    return out


# ----------------------------------------------------------------------------- driver


def _is_current(out: Path, inputs: list[Path]) -> bool:
    return out.is_file() and all(out.stat().st_mtime >= p.stat().st_mtime for p in inputs)


def _summary(path: Path, seconds: float, skipped: bool) -> dict[str, Any]:
    frame = pd.read_parquet(path, columns=["circuit_id", "y_single"])
    return {
        "path": str(path),
        "rows": int(len(frame)),
        "circuits": int(frame["circuit_id"].nunique()),
        "positive_rate": float(frame["y_single"].mean()),
        "n_m4_features": len(M4_FEATURES),
        "n_m5_features": len(M5_FEATURES),
        "seconds": round(seconds, 1),
        "skipped": skipped,
    }


def run(cfg: Config, force: bool = False) -> dict[str, Any]:
    """Write ``circuit_day.parquet`` from the synthetic and county tables (skips if current)."""
    started = time.perf_counter()
    paths = {name: cfg.processed / name for name in INPUTS}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run `{INPUTS[name]}` first")
    out_path = cfg.processed / OUT_FILE
    if not force and _is_current(out_path, list(paths.values())):
        logger.info("%s is up to date; skipping", out_path.name)
        return _summary(out_path, time.perf_counter() - started, skipped=True)
    if tuple(cfg.get("features.circuit_history_days")) != HISTORY_DAYS:
        raise ConfigError(f"features.circuit_history_days must be {list(HISTORY_DAYS)}")
    if tuple(cfg.get("features.ami_windows_days")) != AMI_WINDOWS:
        raise ConfigError(f"features.ami_windows_days must be {list(AMI_WINDOWS)}")

    start = pd.Timestamp(year=min(int(y) for y in cfg.get("years.train")), month=1, day=1)
    end = pd.Timestamp(year=max(int(y) for y in cfg.get("years.test")), month=12, day=31)
    tables = {
        name: read_table(path, INPUT_CONTRACTS[name])
        if name in INPUT_CONTRACTS
        else pd.read_parquet(path)
        for name, path in paths.items()
    }
    logger.info("building circuit-day features %s..%s", start.date(), end.date())
    day = build_circuit_day(
        tables["circuits.parquet"],
        tables["singles.parquet"],
        tables["ami_daily.parquet"],
        tables["county_features.parquet"],
        tables["county_predictions.parquet"],
        start,
        end,
        tables["trim_events.parquet"],
        tables["equipment.parquet"],
        tables["equipment_events.parquet"],
        cfg.syn("condition"),
    )
    write_table(day, out_path)
    summary = _summary(out_path, time.perf_counter() - started, skipped=False)
    logger.info(
        "wrote %s: %d rows, %d circuits, positive rate %.4f",
        out_path.name,
        summary["rows"],
        summary["circuits"],
        summary["positive_rate"],
    )
    return summary
