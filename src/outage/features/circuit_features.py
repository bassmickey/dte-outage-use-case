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
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from outage.config import Config, ConfigError
from outage.contracts import write_table
from outage.features.county_features import weather_columns
from outage.synthetic.circuits import with_ami_coverage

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
    "county_features.parquet": "python -m outage train-county",
    "county_predictions.parquet": "python -m outage train-county",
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
HIDDEN_COLUMNS = frozenset({"health", "incipient_active", "incipient_at_single", "detectable"})

STATIC_FEATURES = [
    "length_mi",
    "pct_overhead",
    "tree_canopy_pct",
    "pole_age_yrs",
    "years_since_trim",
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

M4_FEATURES = [
    *STATIC_FEATURES,
    *WEATHER_FEATURES,
    *SEASON_FEATURES,
    *COUNTY_MODEL_FEATURES,
    *HISTORY_FEATURES,
]
M5_FEATURES = [*M4_FEATURES, *AMI_FEATURES]

_CIRCUIT_COLUMNS = (
    "circuit_id",
    "county_fips",
    "length_mi",
    "pct_overhead",
    "tree_canopy_pct",
    "pole_age_yrs",
    "years_since_trim",
    "n_customers",
    "voltage_kv",
    "rural",
    "has_ami",
)
_SINGLES_COLUMNS = ("circuit_id", "date", "hidden_behind_multiple")
_AMI_COLUMNS = ("circuit_id", "date", *AMI_RAW)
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
) -> pd.DataFrame:
    """Assemble the circuit x day table (SYNTHETIC circuits, singles and AMI; real weather).

    ``start`` and ``end`` are the first and last local dates of the calendar grid. History and
    AMI windows are computed on the full calendar grid and truncated at ``start`` (the first
    days of the grid therefore see shorter windows).
    """
    _check_columns(circuits, _CIRCUIT_COLUMNS, "circuits")
    _check_columns(singles, _SINGLES_COLUMNS, "singles")
    _check_columns(ami, _AMI_COLUMNS, "ami_daily")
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
    for name in ("length_mi", "pct_overhead", "tree_canopy_pct", "pole_age_yrs"):
        columns[name] = base[name].to_numpy(dtype=np.float32)
    for name in ("years_since_trim", "n_customers", "voltage_kv", "rural"):
        columns[name] = base[name].to_numpy(dtype=np.float32)
    for name in (*WEATHER_FEATURES, *SEASON_FEATURES, *COUNTY_MODEL_FEATURES):
        columns[name] = base[name].to_numpy(dtype=np.float32)
    columns["leaf_canopy"] = columns["leaf_on"] * columns["tree_canopy_pct"]
    overhead_mi = columns["length_mi"].astype(np.float64) * columns["pct_overhead"]
    columns["exposure"] = np.log(np.maximum(overhead_mi, EXPOSURE_FLOOR)).astype(np.float32)
    for name, grid in history.items():
        columns[name] = take(grid)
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
    tables = {name: pd.read_parquet(path) for name, path in paths.items()}
    logger.info("building circuit-day features %s..%s", start.date(), end.date())
    day = build_circuit_day(
        tables["circuits.parquet"],
        tables["singles.parquet"],
        tables["ami_daily.parquet"],
        tables["county_features.parquet"],
        tables["county_predictions.parquet"],
        start,
        end,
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
