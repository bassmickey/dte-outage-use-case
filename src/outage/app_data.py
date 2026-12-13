"""The ``app-data`` step: small tables for the Streamlit app, written to ``data/app/``.

Reads the processed outputs of the earlier steps and writes the ``app_*`` contracts, the county
GeoJSON (``counties.geojson``) and ``metrics.json``. A required input missing raises an error that
names the CLI step to run. An optional input only enriches an output: when it is missing, the
output is left out (or its columns are left empty) with a logged warning. A rerun is skipped when
every expected output is newer than every input.

Storm Events are never model features; they only label storms and mark reports on the map. The
circuit and AMI layers are synthetic, and the app says so. ``app_condition`` (test period, first
day of each month) is SYNTHETIC: circuit condition as known at the start of the day, except tree
canopy, which is REAL (NLCD) where the circuit's ``canopy_source`` says so.
"""

from __future__ import annotations

import json
import logging
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from outage.config import Config
from outage.contracts import APP_FILES, APP_GEOJSON, APP_METRICS, CONTRACTS, write_table
from outage.models.explain import rephrase
from outage.targets.events import top_events

log = logging.getLogger(__name__)

MB = 1024 * 1024
DEFAULT_CLUSTER_HOURS = 48
JITTER_DEG = 0.05
JITTER_SEED = 0
COORD_DECIMALS = 4
AMI_LOOKBACK_DAYS = 35
PRED_KEY = ["county_fips", "date"]
PRED_FLOAT_COLS = ("p_day_ahead", "p_perfect", "customer_hours_pred")
WEATHER_APP_COLS = ("fc1_gust_max_mph", "leaf_on")  # from county_features, known on D-1
PRED_TEXT_COLS = ("driver_1", "driver_2", "driver_3", "split")

# Processed input file -> the CLI step that writes it (named in error messages).
STEP_FOR: dict[str, str] = {
    "counties.parquet": "download-census",
    "county_shapes.geojson": "download-census",
    "county_customers.parquet": "download-eaglei",
    "coverage.parquet": "download-eaglei",
    "storm_events.parquet": "download-storms",
    "county_hour.parquet": "build-targets",
    "county_day.parquet": "build-targets",
    "events.parquet": "build-targets",
    "county_predictions.parquet": "train-county",
    "county_features.parquet": "train-county",
    "circuits.parquet": "synth",
    "ami_daily.parquet": "synth",
    "waveforms.parquet": "synth",
    "waveform_metrics.parquet": "synth",
    "circuit_day.parquet": "train-circuit",
    "circuit_predictions.parquet": "train-circuit",
    "sweep_daily.parquet": "train-circuit",
}
REQUIRED: tuple[str, ...] = (
    "counties.parquet",
    "county_customers.parquet",
    "county_shapes.geojson",
    "county_hour.parquet",
    "county_day.parquet",
    "events.parquet",
)
# Each app table and the processed inputs it needs. Other inputs only enrich a table.
NEEDS: dict[str, tuple[str, ...]] = {
    "app_counties": ("counties.parquet", "county_customers.parquet"),
    "app_storms": ("events.parquet",),
    "app_county_hourly": ("county_hour.parquet",),
    "app_county_daily": ("county_day.parquet",),
    "app_storm_reports": ("storm_events.parquet", "counties.parquet"),
    "app_circuits": ("circuits.parquet",),
    "app_condition": ("circuit_day.parquet",),
    "app_circuit_risk": ("circuit_predictions.parquet", "circuit_day.parquet"),
    "app_ami": ("ami_daily.parquet", "circuit_day.parquet"),
    "app_waveforms": ("waveforms.parquet",),
    "app_waveform_metrics": ("waveform_metrics.parquet",),
    "app_sweep_daily": ("sweep_daily.parquet",),
    "app_coverage": (),
}
METRIC_FILES: dict[str, str] = {
    "county": "county_metrics.json",
    "circuit": "circuit_metrics.json",
    "sweep": "sweep_backtest.json",
    "tail": "tail_metrics.json",
    "synthetic_calibration": "synthetic_calibration.json",
}

_KIND_DTYPE = {
    "str": "object",
    "int": "int64",
    "float": "float64",
    "number": "float64",
    "bool01": "bool",
    "datetime_tz": "datetime64[ns, UTC]",
    "date": "datetime64[ns]",
}


# ---- helpers ---------------------------------------------------------------------------------


def _empty(name: str) -> pd.DataFrame:
    """A zero-row frame with the contract's columns and dtypes."""
    return pd.DataFrame({c.name: pd.Series(dtype=_KIND_DTYPE[c.kind]) for c in CONTRACTS[name]})


def _finish(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Keep the contract's columns, in order; an empty result takes the contract's dtypes."""
    if df.empty:
        return _empty(name)
    return df.loc[:, [c.name for c in CONTRACTS[name]]].reset_index(drop=True)


def _year_span(cfg: Config) -> tuple[int, int]:
    """First training year through last test year (2019-2025 in the default settings)."""
    return int(cfg.get("years.train")[0]), int(cfg.get("years.test")[-1])


def _test_span(cfg: Config) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Jan 1 of the first test year, and Jan 1 after the last test year (end exclusive)."""
    years = [int(y) for y in cfg.get("years.test")]
    return (
        pd.Timestamp(year=min(years), month=1, day=1),
        pd.Timestamp(year=max(years) + 1, month=1, day=1),
    )


def _naive_day(values: pd.Series) -> pd.Series:
    """Naive calendar dates (datetime64[ns], midnight); a tz-aware input keeps its local day."""
    parsed = pd.to_datetime(values)
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_localize(None)
    return parsed.dt.normalize().astype("datetime64[ns]")


def _local_day(utc: pd.Series, tz: Any) -> pd.Series:
    """Local calendar date (naive) of UTC timestamps in ``tz``."""
    return utc.dt.tz_convert(tz).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")


def _unique_ids(bases: pd.Series) -> list[str]:
    """Storm ids from their base dates; a repeated base gets ``_2``, ``_3``, ..."""
    seen: dict[str, int] = {}
    out: list[str] = []
    for base in bases:
        count = seen.get(base, 0) + 1
        seen[base] = count
        out.append(base if count == 1 else f"{base}_{count}")
    return out


def _optional(cfg: Config, fname: str) -> Path | None:
    """The processed input's path, or None with a warning when it is missing."""
    path = cfg.processed / fname
    if path.is_file():
        return path
    log.warning("app-data: %s is missing; run %s to include it", fname, STEP_FOR[fname])
    return None


def _ready(cfg: Config, name: str) -> bool:
    """True when every input the app table needs exists; logs each missing one."""
    missing = [f for f in NEEDS[name] if not (cfg.processed / f).is_file()]
    for fname in missing:
        log.warning(
            "app-data: skipping %s; %s is missing (run %s first)",
            APP_FILES[name],
            fname,
            STEP_FOR[fname],
        )
    return not missing


def _input_files(cfg: Config) -> list[Path]:
    """Every existing input that any output can depend on (freshness check)."""
    files = [cfg.processed / name for name in STEP_FOR]
    files += [cfg.interim / f"eaglei_mi_{year}.parquet" for year in cfg.get("years.eaglei")]
    files += [cfg.models_dir / name for name in METRIC_FILES.values()]
    return [p for p in files if p.is_file()]


def _is_fresh(outputs: list[Path], inputs: list[Path]) -> bool:
    """True when every output exists and is newer than every input."""
    if not all(p.is_file() for p in outputs):
        return False
    newest_input = max((p.stat().st_mtime_ns for p in inputs), default=0)
    oldest_output = min(p.stat().st_mtime_ns for p in outputs)
    return oldest_output > newest_input


def _write_json(path: Path, payload: Any, **kwargs: Any) -> None:
    """Write UTF-8 JSON atomically (temp file, then replace); NaN is refused."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, allow_nan=False, ensure_ascii=False, **kwargs)
    tmp.replace(path)


def _load_json(path: Path) -> Any:
    """A models JSON file, or None (logged) when it is missing."""
    if not path.is_file():
        log.warning("app-data: %s is missing; its metrics are null in metrics.json", path.name)
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _json_safe(node: Any) -> Any:
    """Plain Python values for JSON; NaN and infinity become null."""
    if isinstance(node, np.generic):
        node = node.item()
    if isinstance(node, dict):
        return {str(key): _json_safe(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_json_safe(value) for value in node]
    if isinstance(node, float) and not math.isfinite(node):
        return None
    return node


def _round_coords(node: Any) -> Any:
    """Round every coordinate in a (nested) GeoJSON coordinate array."""
    if not node:
        return node
    if isinstance(node[0], (int, float)):
        return [round(float(value), COORD_DECIMALS) for value in node]
    return [_round_coords(child) for child in node]


def _write_geojson(src: Path, dst: Path) -> int:
    """Copy the county shapes with 4-decimal coordinates and the two properties only."""
    data = json.loads(src.read_text(encoding="utf-8"))
    features = []
    for feat in data.get("features", []):
        props = feat.get("properties") or {}
        geometry = feat["geometry"]
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "county_fips": str(props["county_fips"]),
                    "county": str(props["county"]),
                },
                "geometry": {
                    "type": geometry["type"],
                    "coordinates": _round_coords(geometry.get("coordinates", [])),
                },
            }
        )
    _write_json(dst, {"type": "FeatureCollection", "features": features}, separators=(",", ":"))
    return len(features)


# ---- table builders --------------------------------------------------------------------------


def _counties(cfg: Config) -> pd.DataFrame:
    counties = pd.read_parquet(cfg.processed / "counties.parquet")
    customers = pd.read_parquet(cfg.processed / "county_customers.parquet")
    df = counties.merge(customers, on="county_fips", how="inner", validate="one_to_one")
    if len(df) < len(counties):
        log.warning(
            "app-data: %d counties have no customer count; left out", len(counties) - len(df)
        )
    dte = {
        str(fips).zfill(5): float(info["share"])
        for fips, info in cfg.get("dte.counties", {}).items()
    }
    fips = df["county_fips"]
    frame = pd.DataFrame(
        {
            "county_fips": fips,
            "county": df["county"],
            "customers": df["customers"],
            "lat": df["pop_lat"].astype("float32"),
            "lon": df["pop_lon"].astype("float32"),
            "in_dte": fips.isin(list(dte)),
            "dte_share": fips.map(dte).fillna(0.0).astype("float32"),
        }
    )
    return _finish(frame, "app_counties")


def _storm_report_days(cfg: Config) -> pd.DataFrame | None:
    """Local date and event type of every Storm Events report, or None without the file."""
    path = _optional(cfg, "storm_events.parquet")
    if path is None:
        return None
    events = pd.read_parquet(path, columns=["begin_ts", "event_type"])
    return pd.DataFrame(
        {
            "date": _local_day(events["begin_ts"], cfg.tz),
            "event_type": events["event_type"],
        }
    )


def _storm_event_type(reports: pd.DataFrame | None, start: pd.Timestamp, end: pd.Timestamp):
    """Most common Storm Events type among reports dated within [start, end]; ties go A-Z."""
    if reports is None:
        return None
    inside = reports.loc[reports["date"].between(start, end), "event_type"]
    if inside.empty:
        return None
    counts = inside.value_counts().sort_index().sort_values(ascending=False, kind="stable")
    return str(counts.index[0])


def _storms(cfg: Config) -> pd.DataFrame:
    first, last = _year_span(cfg)
    events = pd.read_parquet(cfg.processed / "events.parquet")
    years = events["start_ts"].dt.tz_convert(cfg.tz).dt.year
    storms = top_events(
        events.loc[years.between(first, last)],
        n=int(cfg.get("app.top_events")),
        tz=cfg.tz,
        cluster_hours=float(cfg.get("targets.storm_cluster_hours", DEFAULT_CLUSTER_HOURS)),
    ).reset_index(drop=True)
    if storms.empty:
        return _empty("app_storms")
    reports = _storm_report_days(cfg)
    starts = storms["storm_date"]
    ends = storms["end_ts"].dt.tz_convert(cfg.tz).dt.tz_localize(None).dt.normalize()
    types = [_storm_event_type(reports, s, e) for s, e in zip(starts, ends, strict=True)]
    labels = [f"{s:%b %d, %Y} · {t or 'Outage event'}" for s, t in zip(starts, types, strict=True)]
    frame = pd.DataFrame(
        {
            "storm_id": _unique_ids(starts.dt.strftime("%Y-%m-%d")),
            "label": labels,
            "start_date": starts,
            "end_date": ends,
            "start_ts": storms["start_ts"],
            "end_ts": storms["end_ts"],
            "peak_customers_out": storms["peak_customers_out"].astype("float64"),
            "customer_hours": storms["customer_hours"].astype("float64"),
            "event_type": types,
        }
    )
    return _finish(frame, "app_storms")


def _county_hourly(cfg: Config) -> pd.DataFrame:
    first, last = _year_span(cfg)
    hourly = pd.read_parquet(
        cfg.processed / "county_hour.parquet",
        columns=["county_fips", "ts_hour", "customers_out"],
    )
    hourly = hourly.loc[hourly["ts_hour"].dt.year.between(first, last)].copy()
    # Round before filtering so that no zero-valued row survives as "nonzero".
    hourly["customers_out"] = np.rint(hourly["customers_out"]).astype("int32")
    hourly = hourly.loc[hourly["customers_out"] > 0]
    return _finish(hourly, "app_county_hourly")


DRIVER_COLS = ("driver_1", "driver_2", "driver_3")


def rephrase_drivers(frame: pd.DataFrame) -> pd.DataFrame:
    """Re-phrase stored ``"name = value"`` drivers, then drop repeats and close up the gaps.

    Each distinct string is phrased once. Per row, a phrase already shown in an earlier driver
    column is blanked, and non-empty drivers move left so ``driver_1`` is always filled first.
    """
    cols = [c for c in DRIVER_COLS if c in frame.columns]
    if not cols or frame.empty:
        return frame
    out = frame.copy()
    for col in cols:
        values = out[col].fillna("").astype(str)
        mapping = {v: rephrase(v) for v in values.unique()}
        out[col] = values.map(mapping)
    grid = out[cols].to_numpy(dtype=object)
    for row in grid:
        kept: list[str] = []
        for text in row:
            if text and text not in kept:
                kept.append(text)
        row[:] = kept + [""] * (len(cols) - len(kept))
    for i, col in enumerate(cols):
        out[col] = grid[:, i]
    return out


def _predictions(cfg: Config) -> pd.DataFrame | None:
    """Day-ahead (B) and perfect-information (A) predictions, one row per county-day."""
    path = _optional(cfg, "county_predictions.parquet")
    if path is None:
        return None
    preds = pd.read_parquet(path)
    preds["date"] = _naive_day(preds["date"])
    day_ahead = preds.loc[
        preds["scenario"] == "B_day_ahead",
        [*PRED_KEY, "p_outage", "customer_hours_pred", "driver_1", "driver_2", "driver_3", "split"],
    ].rename(columns={"p_outage": "p_day_ahead"})
    perfect = preds.loc[preds["scenario"] == "A_perfect", [*PRED_KEY, "p_outage"]].rename(
        columns={"p_outage": "p_perfect"}
    )
    day_ahead = rephrase_drivers(day_ahead)
    return day_ahead.merge(perfect, on=PRED_KEY, how="outer", validate="one_to_one")


def _forecast_weather(cfg: Config) -> pd.DataFrame:
    """County day-ahead forecast gust and the leaf-on flag per county-day (empty if not built)."""
    path = _optional(cfg, "county_features.parquet")
    if path is None:
        return pd.DataFrame({col: pd.Series(dtype="float64") for col in WEATHER_APP_COLS}).assign(
            county_fips=pd.Series(dtype="str"), date=pd.Series(dtype="datetime64[ns]")
        )
    frame = pd.read_parquet(path, columns=[*PRED_KEY, *WEATHER_APP_COLS])
    frame["date"] = _naive_day(frame["date"])
    return frame.drop_duplicates(PRED_KEY, keep="last")


def _county_daily(cfg: Config) -> pd.DataFrame:
    first, last = _year_span(cfg)
    day = pd.read_parquet(
        cfg.processed / "county_day.parquet",
        columns=["county_fips", "date", "y_outage_day", "customer_hours", "max_customers_out"],
    )
    day["date"] = _naive_day(day["date"])
    day = day.loc[day["date"].dt.year.between(first, last)].reset_index(drop=True)
    preds = _predictions(cfg)
    if preds is None:
        for col in PRED_FLOAT_COLS:
            day[col] = np.nan
        for col in PRED_TEXT_COLS:
            day[col] = None
    else:
        day = day.merge(preds, on=PRED_KEY, how="left", validate="many_to_one")
    day = day.merge(_forecast_weather(cfg), on=PRED_KEY, how="left", validate="many_to_one")
    day["y_outage_day"] = day["y_outage_day"].astype("int8")
    for col in ("customer_hours", "max_customers_out", *PRED_FLOAT_COLS, *WEATHER_APP_COLS):
        day[col] = day[col].astype("float32")
    return _finish(day, "app_county_daily")


def _storm_reports(cfg: Config) -> pd.DataFrame:
    first, last = _year_span(cfg)
    events = pd.read_parquet(
        cfg.processed / "storm_events.parquet",
        columns=["begin_ts", "county_fips", "event_type", "magnitude"],
    )
    events = events.loc[events["county_fips"].notna()].copy()
    events["date"] = _local_day(events["begin_ts"], cfg.tz)
    events = events.loc[events["date"].dt.year.between(first, last)]
    centroids = pd.read_parquet(
        cfg.processed / "counties.parquet", columns=["county_fips", "pop_lat", "pop_lon"]
    )
    frame = events.merge(centroids, on="county_fips", how="inner", validate="many_to_one")
    if len(frame) < len(events):
        log.warning("app-data: %d storm reports lack a county centroid", len(events) - len(frame))
    frame = frame.sort_values(["begin_ts", "county_fips"], kind="stable").reset_index(drop=True)
    jitter = np.random.default_rng(JITTER_SEED).uniform(
        -JITTER_DEG, JITTER_DEG, size=(len(frame), 2)
    )
    frame["lat"] = (frame["pop_lat"].to_numpy() + jitter[:, 0]).astype("float32")
    frame["lon"] = (frame["pop_lon"].to_numpy() + jitter[:, 1]).astype("float32")
    frame["magnitude"] = frame["magnitude"].astype("float32")
    return _finish(frame, "app_storm_reports")


def _circuits(cfg: Config) -> pd.DataFrame:
    circuits = pd.read_parquet(cfg.processed / "circuits.parquet")
    frame = pd.DataFrame(
        {
            "circuit_id": circuits["circuit_id"],
            "county_fips": circuits["county_fips"],
            "lat": circuits["lat"].astype("float32"),
            "lon": circuits["lon"].astype("float32"),
            "n_customers": circuits["n_customers"].astype("int32"),
            "length_mi": circuits["length_mi"].astype("float32"),
            "pct_overhead": circuits["pct_overhead"].astype("float32"),
            "tree_canopy_pct": circuits["tree_canopy_pct"].astype("float32"),
            "canopy_source": circuits["canopy_source"].astype(str),
            "has_ami": circuits["has_ami"].astype("int8"),
        }
    )
    return _finish(frame, "app_circuits")


def _circuit_day(cfg: Config, start: pd.Timestamp, end: pd.Timestamp, columns: list[str]):
    """Circuit-day rows for [start, end) with the requested columns, read by date range."""
    frame = pd.read_parquet(
        cfg.processed / "circuit_day.parquet",
        columns=["circuit_id", "date", *columns],
        filters=[("date", ">=", start), ("date", "<", end)],
    )
    frame["date"] = _naive_day(frame["date"])
    return frame


CONDITION_FLOAT_COLS = (
    "years_since_trim",
    "trim_overdue_yrs",
    "veg_encroach_est",
    "pole_age_mean",
    "pole_age_p90",
    "share_poles_over_60",
    "transformer_age_mean",
    "porcelain_cutout_share",
    "sic_arrester_share",
    "covered_conductor_share",
)


def _condition(cfg: Config) -> pd.DataFrame:
    """Circuit condition on the first day of each test month (SYNTHETIC; see the module docstring).

    Keeps the circuit-day rows dated the 1st inside the test span, so the table stays small. A
    circuit without a row on one of those days has no row for that month; no value is invented.
    """
    start, end = _test_span(cfg)
    columns = [*CONDITION_FLOAT_COLS, "replacements_365d"]
    days = _circuit_day(cfg, start, end, columns)
    days = days.loc[days["date"].dt.day == 1].sort_values(["circuit_id", "date"], kind="stable")
    frame = days[["circuit_id", "date"]].copy()
    for col in CONDITION_FLOAT_COLS:
        frame[col] = days[col].astype("float32")
    frame["replacements_365d"] = days["replacements_365d"].fillna(0).astype("int32")
    return _finish(frame.reset_index(drop=True), "app_condition")


def _circuit_risk(cfg: Config) -> pd.DataFrame:
    start, end = _test_span(cfg)
    preds = pd.read_parquet(cfg.processed / "circuit_predictions.parquet")
    preds["date"] = _naive_day(preds["date"])
    preds = rephrase_drivers(preds.loc[(preds["date"] >= start) & (preds["date"] < end)])
    days = _circuit_day(cfg, start, end, ["n_singles", "n_hidden_singles"])
    frame = preds.merge(days, on=["circuit_id", "date"], how="left", validate="many_to_one")
    for col in ("n_singles", "n_hidden_singles"):
        frame[col] = frame[col].fillna(0).astype("int32")
    frame["model"] = frame["model"].astype(str)
    frame["risk"] = frame["risk"].astype("float32")
    return _finish(frame, "app_circuit_risk")


def _ami(cfg: Config) -> pd.DataFrame:
    test_start, end = _test_span(cfg)
    start = test_start - pd.Timedelta(days=AMI_LOOKBACK_DAYS)
    ami = pd.read_parquet(cfg.processed / "ami_daily.parquet")
    ami["date"] = _naive_day(ami["date"])
    ami = ami.loc[(ami["date"] >= start) & (ami["date"] < end)]
    days = _circuit_day(cfg, start, end, ["has_ami", "n_singles"])
    frame = ami.merge(days, on=["circuit_id", "date"], how="left", validate="many_to_one")
    frame = frame.loc[frame["has_ami"] == 1].copy()
    frame["n_singles"] = frame["n_singles"].fillna(0).astype("int32")
    frame["voltage_std_pu"] = frame["voltage_std_pu"].astype("float32")
    return _finish(frame, "app_ami")


def _waveforms(cfg: Config) -> pd.DataFrame:
    frame = pd.read_parquet(
        cfg.processed / "waveforms.parquet",
        columns=["snippet_id", "kind", "t_ms", "voltage_pu"],
    )
    frame["t_ms"] = frame["t_ms"].astype("float32")
    frame["voltage_pu"] = frame["voltage_pu"].astype("float32")
    return _finish(frame, "app_waveforms")


def _waveform_metrics(cfg: Config) -> pd.DataFrame:
    frame = pd.read_parquet(
        cfg.processed / "waveform_metrics.parquet",
        columns=["snippet_id", "kind", "rms_pu", "sag_depth_pu", "duration_ms", "thd_pct"],
    )
    return _finish(frame, "app_waveform_metrics")


def _sweep(cfg: Config) -> pd.DataFrame:
    frame = pd.read_parquet(
        cfg.processed / "sweep_daily.parquet",
        columns=[
            "model",
            "date",
            "n_swept",
            "singles",
            "captured",
            "hidden_singles",
            "hidden_captured",
        ],
    )
    frame["date"] = _naive_day(frame["date"])
    frame["model"] = frame["model"].astype(str)
    frame["n_swept"] = frame["n_swept"].astype("int32")
    return _finish(frame, "app_sweep_daily")


def _coverage(cfg: Config) -> pd.DataFrame:
    by_year: dict[int, float] = {}
    cov_path = _optional(cfg, "coverage.parquet")
    if cov_path is not None:
        cov = pd.read_parquet(cov_path)
        by_year = {int(y): float(c) for y, c in zip(cov["year"], cov["coverage"], strict=True)}
    rows = []
    for year in (int(y) for y in cfg.get("years.eaglei")):
        path = cfg.interim / f"eaglei_mi_{year}.parquet"
        if not path.is_file():
            log.warning("app-data: no EAGLE-I interim file for %d; left out of app_coverage", year)
            continue
        rows.append(
            {
                "year": year,
                "coverage": by_year.get(year, np.nan),
                "eaglei_rows": pq.ParquetFile(path).metadata.num_rows,
                "counties": pd.read_parquet(path, columns=["fips_code"])["fips_code"].nunique(),
            }
        )
    return _finish(pd.DataFrame(rows), "app_coverage")


BUILDERS = {
    "app_counties": _counties,
    "app_storms": _storms,
    "app_county_hourly": _county_hourly,
    "app_county_daily": _county_daily,
    "app_storm_reports": _storm_reports,
    "app_circuits": _circuits,
    "app_condition": _condition,
    "app_circuit_risk": _circuit_risk,
    "app_ami": _ami,
    "app_waveforms": _waveforms,
    "app_waveform_metrics": _waveform_metrics,
    "app_sweep_daily": _sweep,
    "app_coverage": _coverage,
}


# ---- metrics.json ----------------------------------------------------------------------------


def _data_summary(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    coverage = tables["app_coverage"]
    years = [int(y) for y in coverage["year"]]
    circuits = tables.get("app_circuits")
    return {
        "counties": len(tables["app_counties"]),
        "eaglei_years": [min(years), max(years)] if years else None,
        "eaglei_rows": int(coverage["eaglei_rows"].sum()),
        "storms": len(tables["app_storms"]),
        "circuits": None if circuits is None else len(circuits),
    }


def flatten_circuit_metrics(circuit: Any) -> Any:
    """Lift ``circuit_metrics.json``'s ``models`` block to the top level.

    The circuit model nests per-model metrics under ``models``; the app reads ``circuit["M4"]``.
    Other keys (``ami_uplift``, ``notes``, ...) are kept. Anything else passes through.
    """
    if not isinstance(circuit, dict) or not isinstance(circuit.get("models"), dict):
        return circuit
    rest = {k: v for k, v in circuit.items() if k != "models"}
    return {**circuit["models"], **rest}


def _write_metrics(cfg: Config, dst: Path, tables: dict[str, pd.DataFrame]) -> None:
    payload: dict[str, Any] = {
        key: _load_json(cfg.models_dir / name) for key, name in METRIC_FILES.items()
    }
    payload["circuit"] = flatten_circuit_metrics(payload["circuit"])
    payload["data_summary"] = _data_summary(tables)
    payload["built_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    _write_json(dst, _json_safe(payload), indent=2)


# ---- entry point -----------------------------------------------------------------------------


def run(cfg: Config, force: bool = False) -> dict[str, Any]:
    """Write the app tables under ``cfg.app_dir``; skip when every output is up to date.

    Returns ``{"skipped": True}``, or the row count per file, the size of each file in MB and
    the total size in MB.
    """
    for name in REQUIRED:
        path = cfg.processed / name
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run {STEP_FOR[name]} first")

    ready = [name for name in BUILDERS if _ready(cfg, name)]
    outputs = {name: cfg.app_dir / APP_FILES[name] for name in ready}
    outputs[APP_GEOJSON] = cfg.app_dir / APP_GEOJSON
    outputs[APP_METRICS] = cfg.app_dir / APP_METRICS
    if not force and _is_fresh(list(outputs.values()), _input_files(cfg)):
        log.info("app-data: outputs are up to date; skipped (use force to rebuild)")
        return {"skipped": True}

    rows: dict[str, int] = {}
    tables: dict[str, pd.DataFrame] = {}
    for name in ready:
        tables[name] = BUILDERS[name](cfg)
        write_table(tables[name], outputs[name], name)
        rows[APP_FILES[name]] = len(tables[name])
    rows[APP_GEOJSON] = _write_geojson(
        cfg.processed / "county_shapes.geojson", outputs[APP_GEOJSON]
    )
    _write_metrics(cfg, outputs[APP_METRICS], tables)

    sizes = {}
    for path in outputs.values():
        sizes[path.name] = round(path.stat().st_size / MB, 4)
        log.info("app-data: %s %.3f MB", path.name, sizes[path.name])
    total_mb = round(sum(sizes.values()), 4)
    log.info("app-data: %d files, %.3f MB in total", len(sizes), total_mb)
    return {"rows": rows, "sizes_mb": sizes, "total_mb": total_mb}
