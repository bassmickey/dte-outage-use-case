"""Typed column contracts for every table passed between pipeline steps.

Real utility data can replace the synthetic tables as long as it satisfies these contracts.
Every step writes its outputs through :func:`write_table`, which validates first.

Column kinds:
    str          object/string dtype (e.g. 5-digit county FIPS "26163")
    int          integer dtype
    float        floating dtype (ints are accepted too)
    number       any numeric dtype
    bool01       bool, or integers restricted to 0/1
    datetime_tz  timezone-aware datetime64
    date         naive datetime64 holding a calendar day (local Detroit day for daily tables)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from pandas.api import types as ptypes


class ContractError(ValueError):
    """A table does not satisfy its contract."""


@dataclass(frozen=True)
class Column:
    name: str
    kind: str
    nullable: bool = False


def _cols(*specs: tuple) -> tuple[Column, ...]:
    return tuple(Column(*s) for s in specs)


CONTRACTS: dict[str, tuple[Column, ...]] = {
    # ---- ingest -------------------------------------------------------------------------
    "eaglei_mi": _cols(
        ("fips_code", "str"),
        ("county", "str"),
        ("state", "str"),
        ("customers_out", "number"),
        ("ts", "datetime_tz"),
    ),
    "county_customers": _cols(("county_fips", "str"), ("customers", "number")),
    "coverage": _cols(("year", "int"), ("coverage", "float")),
    "counties": _cols(
        ("county_fips", "str"),
        ("county", "str"),
        ("land_area_sqmi", "float"),
        ("pop_lat", "float"),
        ("pop_lon", "float"),
        ("population", "number"),
    ),
    "tracts": _cols(
        ("tract_geoid", "str"),
        ("county_fips", "str"),
        ("population", "number"),
        ("lat", "float"),
        ("lon", "float"),
    ),
    # Real circuit-condition inputs (NLCD tree canopy tiles, ACS year structure built).
    "canopy_tiles": _cols(
        ("year", "int"),
        ("tile_ix", "int"),
        ("tile_iy", "int"),
        ("x0", "float"),
        ("y0", "float"),
        ("x1", "float"),
        ("y1", "float"),
        ("path", "str"),
        ("valid_share", "float"),
        ("mean_canopy", "float", True),
    ),
    "tract_year_built": _cols(
        ("tract_geoid", "str"),
        ("county_fips", "str"),
        ("units_total", "number"),
        ("built_2020_later", "number"),
        ("built_2010_2019", "number"),
        ("built_2000_2009", "number"),
        ("built_1990_1999", "number"),
        ("built_1980_1989", "number"),
        ("built_1970_1979", "number"),
        ("built_1960_1969", "number"),
        ("built_1950_1959", "number"),
        ("built_1940_1949", "number"),
        ("built_1939_earlier", "number"),
        ("median_year_built", "float", True),
    ),
    "storm_events": _cols(
        ("begin_ts", "datetime_tz"),
        ("end_ts", "datetime_tz"),
        ("cz_type", "str"),
        ("cz_fips", "int"),
        ("county_fips", "str", True),
        ("cz_name", "str"),
        ("event_type", "str"),
        ("magnitude", "float", True),
        ("magnitude_type", "str", True),
        ("damage_property", "float", True),
    ),
    "stations": _cols(
        ("station", "str"),
        ("icao", "str"),
        ("name", "str"),
        ("lat", "float"),
        ("lon", "float"),
        ("network", "str"),
    ),
    "county_stations": _cols(
        ("county_fips", "str"),
        ("station", "str"),
        ("icao", "str"),
        ("distance_km", "float"),
        ("weight", "float"),
    ),
    "obs_hourly": _cols(
        ("station", "str"),
        ("valid_time", "datetime_tz"),
        ("gust_max_mph", "float", True),
        ("wind_mean_mph", "float", True),
        ("precip_in", "float", True),
        ("fzra", "bool01"),
        ("ice_accretion_in", "float", True),
        ("temp_f", "float", True),
        ("dewpoint_f", "float", True),
        ("snowdepth_in", "float", True),
    ),
    "forecast_hourly": _cols(
        ("station", "str"),
        ("run_time", "datetime_tz"),
        ("valid_time", "datetime_tz"),
        ("lead_hours", "number"),
        ("forecast_source", "str"),
    ),
    # ---- targets ------------------------------------------------------------------------
    "county_hour": _cols(
        ("county_fips", "str"),
        ("ts_hour", "datetime_tz"),
        ("customers_out", "number"),
        ("pct_out", "float", True),
    ),
    "county_day": _cols(
        ("county_fips", "str"),
        ("date", "date"),
        ("y_outage_day", "bool01"),
        ("customer_hours", "number"),
        ("singles_proxy", "number"),
    ),
    "events": _cols(
        ("event_id", "str"),
        ("county_fips", "str"),
        ("start_ts", "datetime_tz"),
        ("peak_ts", "datetime_tz"),
        ("end_ts", "datetime_tz"),
        ("peak_customers_out", "number"),
        ("customer_hours", "number"),
        ("tail_hours", "float"),
    ),
    # ---- synthetic circuit layer ----------------------------------------------------------
    "circuits": _cols(
        ("circuit_id", "str"),
        ("county_fips", "str"),
        ("lat", "float"),
        ("lon", "float"),
        ("length_mi", "float"),
        ("pct_overhead", "float"),
        ("tree_canopy_pct", "float"),
        ("canopy_source", "str"),
        ("tract_geoid", "str"),
        ("n_customers", "int"),
        ("voltage_kv", "float"),
        ("has_ami", "bool01"),
    ),
    # SYNTHETIC condition records (outage.synthetic.records). Known to a utility when they are
    # dated before D, so features may use rows dated D-1 or earlier.
    "trim_events": _cols(
        ("circuit_id", "str"),
        ("trim_date", "date"),
        ("kind", "str"),
        ("miles", "float"),
    ),
    "equipment": _cols(
        ("asset_id", "str"),
        ("circuit_id", "str"),
        ("asset_type", "str"),
        ("subtype", "str"),
        ("install_date", "date"),
    ),
    "equipment_events": _cols(
        ("event_date", "date"),
        ("circuit_id", "str"),
        ("asset_id", "str"),
        ("asset_type", "str"),
        ("kind", "str"),
        ("new_subtype", "str"),
    ),
    # Hidden ground truth for evaluation only; never a model feature.
    "equipment_hidden": _cols(("asset_id", "str"), ("frailty", "float")),
    "condition_hidden": _cols(
        ("circuit_id", "str"),
        ("date", "date"),
        ("veg_encroach", "float"),
        ("equip_log_hazard", "float"),
        ("health", "float"),
        ("health_static", "float"),
    ),
    "expected_rate_hidden": _cols(
        ("circuit_id", "str"),
        ("date", "date"),
        ("rate_observed", "float"),
        ("rate_dayahead", "float"),
    ),
    "incipient_hidden": _cols(
        ("circuit_id", "str"),
        ("date", "date"),
        ("incipient_active", "bool01"),
        ("detectable", "bool01"),
    ),
    "singles": _cols(
        ("circuit_id", "str"),
        ("start_ts", "datetime_tz"),
        ("customers_affected", "int"),
        ("hidden_behind_multiple", "bool01"),
    ),
    "ami_daily": _cols(
        ("circuit_id", "str"),
        ("date", "date"),
        ("momentary_count", "number", True),
        ("sag_count", "number", True),
        ("last_gasp_restore_pairs", "number", True),
        ("voltage_std_pu", "float", True),
        ("incipient_signature_count", "number", True),
        ("pct_meters_reporting", "float", True),
    ),
    # ---- app tables (data/app/, committed, small) -----------------------------------------
    "app_counties": _cols(
        ("county_fips", "str"),
        ("county", "str"),
        ("customers", "number"),
        ("lat", "float"),
        ("lon", "float"),
        ("in_dte", "bool01"),
        ("dte_share", "float"),
    ),
    "app_storms": _cols(
        ("storm_id", "str"),
        ("label", "str"),
        ("start_date", "date"),
        ("end_date", "date"),
        ("start_ts", "datetime_tz"),
        ("end_ts", "datetime_tz"),
        ("peak_customers_out", "number"),
        ("customer_hours", "number"),
        ("event_type", "str", True),
    ),
    # Nonzero county-hours only (absent = 0), 2019-2025.
    "app_county_hourly": _cols(
        ("county_fips", "str"),
        ("ts_hour", "datetime_tz"),
        ("customers_out", "int"),
    ),
    "app_county_daily": _cols(
        ("county_fips", "str"),
        ("date", "date"),
        ("y_outage_day", "bool01"),
        ("customer_hours", "number"),
        ("max_customers_out", "number"),
        ("p_day_ahead", "float", True),
        ("p_perfect", "float", True),
        ("customer_hours_pred", "float", True),
        ("driver_1", "str", True),
        ("driver_2", "str", True),
        ("driver_3", "str", True),
        ("split", "str", True),
        ("fc1_gust_max_mph", "float", True),  # county day-ahead forecast max gust
        ("leaf_on", "float", True),
    ),
    "app_storm_reports": _cols(
        ("county_fips", "str"),
        ("begin_ts", "datetime_tz"),
        ("date", "date"),
        ("event_type", "str"),
        ("magnitude", "float", True),
        ("lat", "float"),
        ("lon", "float"),
    ),
    "app_circuits": _cols(
        ("circuit_id", "str"),
        ("county_fips", "str"),
        ("lat", "float"),
        ("lon", "float"),
        ("n_customers", "int"),
        ("length_mi", "float"),
        ("pct_overhead", "float"),
        ("tree_canopy_pct", "float"),
        ("canopy_source", "str"),
        ("has_ami", "bool01"),
    ),
    # Test period, first day of each month: circuit condition as known at the start of that day
    # (from circuit_day.parquet). SYNTHETIC. Equipment columns are NaN where a circuit has no
    # asset of that type.
    "app_condition": _cols(
        ("circuit_id", "str"),
        ("date", "date"),
        ("years_since_trim", "float"),
        ("trim_overdue_yrs", "float"),
        ("veg_encroach_est", "float"),
        ("pole_age_mean", "float", True),
        ("pole_age_p90", "float", True),
        ("share_poles_over_60", "float", True),
        ("transformer_age_mean", "float", True),
        ("porcelain_cutout_share", "float", True),
        ("sic_arrester_share", "float", True),
        ("covered_conductor_share", "float", True),
        ("replacements_365d", "number"),
    ),
    # Test period only; model in {"M4", "M5", "M5_cov50"}.
    "app_circuit_risk": _cols(
        ("circuit_id", "str"),
        ("date", "date"),
        ("model", "str"),
        ("risk", "float"),
        ("driver_1", "str", True),
        ("driver_2", "str", True),
        ("driver_3", "str", True),
        ("n_singles", "int"),
        ("n_hidden_singles", "int"),
    ),
    "app_ami": _cols(
        ("circuit_id", "str"),
        ("date", "date"),
        ("momentary_count", "number", True),
        ("sag_count", "number", True),
        ("last_gasp_restore_pairs", "number", True),
        ("voltage_std_pu", "float", True),
        ("incipient_signature_count", "number", True),
        ("n_singles", "int"),
    ),
    "app_waveforms": _cols(
        ("snippet_id", "str"),
        ("kind", "str"),
        ("t_ms", "float"),
        ("voltage_pu", "float"),
    ),
    "app_waveform_metrics": _cols(
        ("snippet_id", "str"),
        ("kind", "str"),
        ("rms_pu", "float"),
        ("sag_depth_pu", "float"),
        ("duration_ms", "float"),
        ("thd_pct", "float"),
    ),
    "app_sweep_daily": _cols(
        ("model", "str"),
        ("date", "date"),
        ("n_swept", "int"),
        ("singles", "number"),
        ("captured", "number"),
        ("hidden_singles", "number"),
        ("hidden_captured", "number"),
    ),
    "app_coverage": _cols(
        ("year", "int"),
        ("coverage", "float", True),
        ("eaglei_rows", "int"),
        ("counties", "int"),
    ),
}

# File name in data/app/ for each app contract.
APP_FILES: dict[str, str] = {
    "app_counties": "counties.parquet",
    "app_storms": "storms.parquet",
    "app_county_hourly": "county_hourly.parquet",
    "app_county_daily": "county_daily.parquet",
    "app_storm_reports": "storm_reports.parquet",
    "app_circuits": "circuits.parquet",
    "app_condition": "condition.parquet",
    "app_circuit_risk": "circuit_risk.parquet",
    "app_ami": "ami.parquet",
    "app_waveforms": "waveforms.parquet",
    "app_waveform_metrics": "waveform_metrics.parquet",
    "app_sweep_daily": "sweep_daily.parquet",
    "app_coverage": "coverage.parquet",
}
APP_GEOJSON = "counties.geojson"  # simplified county polygons, properties county_fips, county
APP_METRICS = "metrics.json"  # combined metrics, see outage.app_data


def _kind_ok(series: pd.Series, kind: str) -> bool:
    if kind == "str":
        return ptypes.is_string_dtype(series) or ptypes.is_object_dtype(series)
    if kind == "int":
        return ptypes.is_integer_dtype(series) and not ptypes.is_bool_dtype(series)
    if kind in {"float", "number"}:
        return ptypes.is_numeric_dtype(series) and not ptypes.is_bool_dtype(series)
    if kind == "bool01":
        if ptypes.is_bool_dtype(series):
            return True
        return ptypes.is_integer_dtype(series) and bool(series.dropna().isin([0, 1]).all())
    if kind == "datetime_tz":
        return isinstance(series.dtype, pd.DatetimeTZDtype)
    if kind == "date":
        return ptypes.is_datetime64_dtype(series) and not isinstance(
            series.dtype, pd.DatetimeTZDtype
        )
    raise ContractError(f"unknown column kind: {kind}")


def validate(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """Check ``df`` against the named contract. Returns ``df`` unchanged; raises ContractError."""
    if table not in CONTRACTS:
        raise ContractError(f"no contract named {table!r}")
    problems: list[str] = []
    for col in CONTRACTS[table]:
        if col.name not in df.columns:
            problems.append(f"missing column {col.name!r}")
            continue
        series = df[col.name]
        if not _kind_ok(series, col.kind):
            problems.append(f"column {col.name!r} has dtype {series.dtype}, expected {col.kind}")
        elif not col.nullable and series.isna().any():
            problems.append(f"column {col.name!r} has nulls")
    if problems:
        raise ContractError(f"{table}: " + "; ".join(problems))
    return df


def write_table(df: pd.DataFrame, path: Path, table: str | None = None) -> Path:
    """Validate (when ``table`` is given) and write ``df`` to Parquet, creating folders."""
    if table is not None:
        validate(df, table)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")  # unique per process
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return path


def read_table(path: Path, table: str | None = None) -> pd.DataFrame:
    """Read a Parquet table and validate it when ``table`` is given."""
    df = pd.read_parquet(path)
    if table is not None:
        validate(df, table)
    return df
