"""County-day feature table: observed vs day-ahead vs two-day-ahead weather plus context.

``run(cfg)`` writes ``data/processed/county_features.parquet`` (one row per ``county_day``
row; contract ``county_day`` plus the columns below) and
``data/processed/obs_county_hourly.parquet``
(``county_fips, valid_time, gust_max_mph, precip_in, fzra``: inverse-distance weighted hourly
observations, used later for storm-hour timing). Both are skipped when newer than every input.

Weather columns (``{v}_`` with v in obs, fc1, fc2; see ``weather_features`` for definitions)
-------------------------------------------------------------------------------------------
Base (the same in all three versions): ``gust_max_mph, wind_max_mph, gust40_hrs, gust50_hrs,
precip_in, precip_max6h_in, temp_min_c, temp_max_c, cold_hrs, hot_hrs``.
Extras: ``obs_`` adds ``fzra_hrs, ice_accretion_in, snowdepth_in``; ``fc1_``/``fc2_`` add
``pzr_max, thunder_max, snow_in, ice_in``. ``{v}_n_stations`` counts stations used and
``fc1_forecast_source`` / ``fc2_forecast_source`` ("NBS", "GFS" or "MIXED") record the product;
neither is a feature.

Other features (same in every version)
--------------------------------------
Antecedent: ``obs_precip_3d_in``, ``obs_precip_7d_in`` observed precipitation over the 3 / 7 days
ending at D-2 (``features.antecedent_days``).
Season: ``doy_sin``, ``doy_cos`` (day of year / 365.25), ``leaf_on`` (month in
``features.leaf_on_months``).
Static: ``customers``, ``land_area_sqmi``, ``customers_per_sqmi``.
History from ``county_day`` over the 7 / 365 days ending at D-2 (``features.history_days``):
``outage_days_7d``, ``outage_days_365d``, ``singles_proxy_7d``, ``singles_proxy_365d``.

Filter/flag columns that are NEVER features
-------------------------------------------
``has_obs`` (``obs_n_stations > 0``), ``has_fc1``, ``has_fc2``, ``coverage`` (EAGLE-I coverage of
that year, NaN when unknown; its availability depends on the year), ``*_n_stations``,
``*_forecast_source``, the targets (``y_outage_day, customer_hours, singles_proxy,
max_customers_out``), ``county_fips`` and ``date``.

Leakage rules
-------------
* ``fc1_`` uses the latest run at or before 13 UTC on D-1, ``fc2_`` the latest at or before
  13 UTC on D-2 (``nbm.select_day_ahead``; cutoff ``nbm.issue_cutoff_hour_utc``).
* Antecedent and history windows end at D-2 inclusive: the forecast is issued around 13-14 UTC
  on D-1, so D-1 is not yet a complete day. The lag is the same in every scenario.
* The target day D and everything after it never enters a history or antecedent feature.
* Scenario D (train ``obs_``, score ``fc1_``) renames the base columns with :func:`as_base`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from outage.config import Config
from outage.contracts import read_table, write_table
from outage.features import weather_features as wf
from outage.ingest import nbm

log = logging.getLogger(__name__)

VERSIONS = ("obs", "fc1", "fc2")
BASE_WEATHER = (
    "gust_max_mph",
    "wind_max_mph",
    "gust40_hrs",
    "gust50_hrs",
    "precip_in",
    "precip_max6h_in",
    "temp_min_c",
    "temp_max_c",
    "cold_hrs",
    "hot_hrs",
)
OBS_EXTRA = ("fzra_hrs", "ice_accretion_in", "snowdepth_in")
FC_EXTRA = ("pzr_max", "thunder_max", "snow_in", "ice_in")
ANTECEDENT = ("obs_precip_3d_in", "obs_precip_7d_in")
SEASON = ("doy_sin", "doy_cos", "leaf_on")
STATIC = ("customers", "land_area_sqmi", "customers_per_sqmi")
HISTORY = ("outage_days_7d", "outage_days_365d", "singles_proxy_7d", "singles_proxy_365d")
TARGETS = ("y_outage_day", "customer_hours", "singles_proxy", "max_customers_out")
FLAG_COLUMNS = (
    "has_obs",
    "has_fc1",
    "has_fc2",
    "coverage",
    "obs_hours",
    "obs_n_stations",
    "fc1_n_stations",
    "fc2_n_stations",
    "fc1_forecast_source",
    "fc2_forecast_source",
)
KEY_COLUMNS = ("county_fips", "date")

FC_READ_COLUMNS = (
    "station",
    "run_time",
    "valid_time",
    "forecast_source",
    "tmp_f",
    "wsp_mph",
    "gst_mph",
    "q06_in",
    "t03",
    "t06",
    "pzr",
    "snow_in",
    "ice_in",
)

OUT_FEATURES = "county_features.parquet"
OUT_HOURLY = "obs_county_hourly.parquet"

# input file -> CLI step that creates it
INPUTS = {
    "obs_hourly.parquet": "python -m outage download-weather --kind observed",
    "forecast_hourly.parquet": "python -m outage download-weather --kind forecast",
    "county_stations.parquet": "python -m outage download-weather",
    "county_day.parquet": "python -m outage build-targets",
    "counties.parquet": "python -m outage download-census",
    "coverage.parquet": "python -m outage download-eaglei",
}


# ----------------------------------------------------------------------------- registry


def weather_columns(version: str) -> list[str]:
    """Day-D weather columns of one version (``obs``, ``fc1`` or ``fc2``)."""
    if version not in VERSIONS:
        raise ValueError(f"unknown feature version {version!r}; expected one of {VERSIONS}")
    extra = OBS_EXTRA if version == "obs" else FC_EXTRA
    return [f"{version}_{name}" for name in (*BASE_WEATHER, *extra)]


def feature_columns(version: str) -> list[str]:
    """Model features for a version: weather + antecedent + season + static + history."""
    return [*weather_columns(version), *ANTECEDENT, *SEASON, *STATIC, *HISTORY]


def base_feature_columns() -> list[str]:
    """Version-neutral features: ``w_*`` base weather + antecedent + season + static + history."""
    return [*(f"w_{n}" for n in BASE_WEATHER), *ANTECEDENT, *SEASON, *STATIC, *HISTORY]


def as_base(df: pd.DataFrame, version: str) -> pd.DataFrame:
    """Rename ``{version}_{name}`` to ``w_{name}`` for the base weather columns.

    A model trained with ``as_base(df, "obs")`` can then be scored on ``as_base(df, "fc1")``
    (scenario D). Columns that are not base weather keep their names.
    """
    if version not in VERSIONS:
        raise ValueError(f"unknown feature version {version!r}; expected one of {VERSIONS}")
    mapping = {f"{version}_{n}": f"w_{n}" for n in BASE_WEATHER}
    return df.rename(columns=mapping)


# ----------------------------------------------------------------------------- inputs


def _input_paths(cfg: Config) -> dict[str, Path]:
    paths = {}
    for name, step in INPUTS.items():
        path = cfg.processed / name
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; create it with `{step}`")
        paths[name] = path
    return paths


def _up_to_date(cfg: Config, paths: dict[str, Path]) -> bool:
    outputs = [cfg.processed / OUT_FEATURES, cfg.processed / OUT_HOURLY]
    if not all(p.is_file() for p in outputs):
        return False
    newest_input = max(p.stat().st_mtime for p in paths.values())
    return min(p.stat().st_mtime for p in outputs) >= newest_input


def _summary(path: Path) -> dict[str, Any]:
    flags = pd.read_parquet(path, columns=["has_obs", "has_fc1"])
    return {
        "rows": int(len(flags)),
        "has_fc1": float(flags["has_fc1"].mean()) if len(flags) else 0.0,
        "has_obs": float(flags["has_obs"].mean()) if len(flags) else 0.0,
    }


def _prefixed(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    def new(name: str) -> str:
        return name if name in KEY_COLUMNS or name.startswith(prefix) else f"{prefix}{name}"

    return df.rename(columns={c: new(c) for c in df.columns})


# ----------------------------------------------------------------------------- builders


def _day(series: pd.Series) -> pd.Series:
    return series.astype("datetime64[ns]")


def _forecast_county_daily(
    path: Path, county_stations: pd.DataFrame, cfg: Config, lead_days: int
) -> pd.DataFrame:
    """County-day forecast features for one lead, processed one station at a time."""
    tz = cfg.tz
    cutoff = cfg.get("nbm.issue_cutoff_hour_utc")
    thresholds = cfg.get("features.gust_thresholds_mph")
    cold_c, hot_c = cfg.get("features.cold_c"), cfg.get("features.hot_c")
    available = set(pq.read_schema(path).names)
    columns = [c for c in FC_READ_COLUMNS if c in available]
    parts = []
    for icao in sorted(county_stations["icao"].unique()):
        raw = pd.read_parquet(path, columns=columns, filters=[("station", "==", icao)])
        selected = nbm.select_day_ahead(raw, lead_days=lead_days, tz=tz, cutoff_hour_utc=cutoff)
        parts.append(wf.fc_station_daily(selected, tz, thresholds, cold_c, hot_c))
    station_daily = pd.concat(parts, ignore_index=True)
    weighted = wf.county_weighted(station_daily, county_stations, key="icao")
    source = wf.county_forecast_source(station_daily, county_stations, key="icao")
    return weighted.merge(source, on=list(KEY_COLUMNS), how="left")


def _hourly_county(obs: pd.DataFrame, county_stations: pd.DataFrame) -> pd.DataFrame:
    hourly = pd.DataFrame(
        {
            "station": obs["station"],
            "valid_time": obs["valid_time"],
            "gust_max_mph": wf.effective_gust(obs["gust_max_mph"], obs["wind_mean_mph"]),
            "precip_in": obs["precip_in"],
            "fzra": obs["fzra"].astype("float64"),
        }
    )
    out = wf.county_weighted(
        hourly,
        county_stations,
        key="station",
        time_col="valid_time",
        value_cols=["gust_max_mph", "precip_in", "fzra"],
    )
    return out.drop(columns="n_stations")


def _season(dates: pd.Series, leaf_months: list[int]) -> pd.DataFrame:
    angle = 2.0 * np.pi * dates.dt.dayofyear.to_numpy() / 365.25
    return pd.DataFrame(
        {
            "doy_sin": np.sin(angle),
            "doy_cos": np.cos(angle),
            "leaf_on": dates.dt.month.isin(leaf_months).astype("int64").to_numpy(),
        },
        index=dates.index,
    )


def history_features(
    county_day: pd.DataFrame, windows: list[int], end_lag_days: int = 2
) -> pd.DataFrame:
    """Outage days and singles proxy over the ``n`` days ending at ``D - end_lag_days``."""
    frame = county_day[["county_fips", "date"]].assign(
        outage=county_day["y_outage_day"].astype("float64"),
        singles=county_day["singles_proxy"].astype("float64"),
    )
    outage = wf.trailing_sums(frame, "outage", windows, end_lag_days, "outage_days_{n}d")
    singles = wf.trailing_sums(frame, "singles", windows, end_lag_days, "singles_proxy_{n}d")
    return outage.merge(singles, on=list(KEY_COLUMNS))


def build_features(
    cfg: Config,
    county_day: pd.DataFrame,
    counties: pd.DataFrame,
    coverage: pd.DataFrame,
    obs_daily: pd.DataFrame,
    fc1: pd.DataFrame,
    fc2: pd.DataFrame,
) -> pd.DataFrame:
    """Join targets with weather, antecedent, season, static, history and flag columns."""
    end_lag = 2
    out = county_day.assign(date=_day(county_day["date"])).reset_index(drop=True)

    antecedent_days = list(cfg.get("features.antecedent_days"))
    antecedent = wf.antecedent_precip(obs_daily, antecedent_days, end_lag)
    antecedent = antecedent.rename(
        columns={f"precip_{n}d_in": f"obs_precip_{n}d_in" for n in antecedent_days}
    )
    history = history_features(county_day, list(cfg.get("features.history_days")), end_lag)

    for frame in (
        _prefixed(obs_daily, "obs_"),
        _prefixed(fc1, "fc1_"),
        _prefixed(fc2, "fc2_"),
        antecedent,
        history,
    ):
        out = out.merge(frame, on=list(KEY_COLUMNS), how="left")

    out = out.merge(counties[["county_fips", "land_area_sqmi"]], on="county_fips", how="left")
    out["customers_per_sqmi"] = out["customers"] / out["land_area_sqmi"]
    out = pd.concat([out, _season(out["date"], list(cfg.get("features.leaf_on_months")))], axis=1)

    for version in VERSIONS:
        n_col = f"{version}_n_stations"
        out[n_col] = out[n_col].fillna(0).astype("int64")
    out["has_obs"] = out["obs_n_stations"] > 0
    out["has_fc1"] = out["fc1_n_stations"] > 0
    out["has_fc2"] = out["fc2_n_stations"] > 0
    cov = coverage.set_index("year")["coverage"].astype("float64")
    out["coverage"] = out["date"].dt.year.map(cov).astype("float64")

    wanted = {c for v in VERSIONS for c in feature_columns(v)}
    missing = sorted(wanted - set(out.columns))
    if missing:
        raise ValueError(
            f"feature registry columns missing from the built table (check features.* in "
            f"settings): {missing}"
        )
    return out


# ----------------------------------------------------------------------------- entry point


def run(cfg: Config, force: bool = False) -> dict[str, Any]:
    """Build ``county_features.parquet`` and ``obs_county_hourly.parquet``; skip when current."""
    paths = _input_paths(cfg)
    out_path = cfg.processed / OUT_FEATURES
    if not force and _up_to_date(cfg, paths):
        log.info("county features are up to date, skipped")
        return _summary(out_path)

    tz = cfg.tz
    obs = pd.read_parquet(paths["obs_hourly.parquet"])
    county_stations = read_table(paths["county_stations.parquet"], "county_stations")
    county_day = read_table(paths["county_day.parquet"], "county_day")
    counties = pd.read_parquet(paths["counties.parquet"])
    coverage = pd.read_parquet(paths["coverage.parquet"])

    obs_station = wf.obs_station_daily(
        obs,
        tz,
        cfg.get("features.gust_thresholds_mph"),
        cfg.get("features.cold_c"),
        cfg.get("features.hot_c"),
    )
    obs_daily = wf.county_weighted(obs_station, county_stations, key="station")
    fc1 = _forecast_county_daily(paths["forecast_hourly.parquet"], county_stations, cfg, 1)
    fc2 = _forecast_county_daily(paths["forecast_hourly.parquet"], county_stations, cfg, 2)

    features = build_features(cfg, county_day, counties, coverage, obs_daily, fc1, fc2)
    write_table(features, out_path, "county_day")
    write_table(_hourly_county(obs, county_stations), cfg.processed / OUT_HOURLY)

    result = {
        "rows": int(len(features)),
        "has_fc1": float(features["has_fc1"].mean()),
        "has_obs": float(features["has_obs"].mean()),
    }
    log.info("county features: %s", result)
    return result
