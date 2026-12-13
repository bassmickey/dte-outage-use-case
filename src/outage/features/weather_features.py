"""Daily weather features per station and county: observed (ASOS) and forecast (NBS/GFS).

All functions are pure (frames in, frames out). A "day" is the LOCAL calendar day in the
configured time zone (America/Detroit, DST-aware: a spring-forward day has 23 hours and a
fall-back day 25). Station tables carry a naive ``date`` column holding that local day.

Observed station-day features (:func:`obs_station_daily`, from hourly ASOS)
-----------------------------------------------------------------------------
``gust_max_mph``      max hourly gust; an hour without a reported gust uses its mean wind speed
                      (a gust is never below the sustained wind), so calm days are not NaN
``wind_max_mph``      max hourly mean wind
``gust40_hrs``, ``gust50_hrs``  hours with gust >= each ``features.gust_thresholds_mph``
                      (same effective gust as above; column name is ``gust{threshold}_hrs``)
``precip_in``         sum of hourly precipitation (NaN when no hour reported it)
``precip_max6h_in``   largest trailing 6-hour sum of hourly precipitation inside the day
``fzra_hrs``          hours flagged freezing rain
``ice_accretion_in``  sum of hourly ice accretion (0 when none reported)
``temp_min_c``, ``temp_max_c``  daily extremes of hourly temperature, converted from degF
``cold_hrs``, ``hot_hrs``       hours below ``features.cold_c`` / above ``features.hot_c`` (deg C)
``snowdepth_in``      max snow depth
``obs_hours``         number of hours with an observation (days with few hours are less reliable)

Forecast station-day features (:func:`fc_station_daily`, from ``nbm.select_day_ahead``)
-----------------------------------------------------------------------------------------
The input holds the rows of ONE chosen run per station and target day, restricted to the valid
times inside that local day. NBS guidance is 3-hourly, so one record stands for 3 hours.

``gust_max_mph``, ``wind_max_mph``  max of ``gst_mph`` / ``wsp_mph`` (gust stays NaN for GFS)
``gust40_hrs``, ``gust50_hrs``      records with ``gst_mph`` >= threshold, times 3 (NaN if no gust)
``precip_in``         sum of ``q06_in`` over the 6-hourly records inside the day
``precip_max6h_in``   max ``q06_in`` (the 6-hour amounts are already non-overlapping windows)
``temp_min_c``, ``temp_max_c``  extremes of the 3-hourly temperatures (a slightly narrower range
                      than hourly observations; this bias is the same in training and scoring)
``cold_hrs``, ``hot_hrs``           records below / above the thresholds, times 3
``snow_in``, ``ice_in``             sums of the 6-hour snow and ice amounts
``pzr_max``           max freezing-rain probability (%)
``thunder_max``       max of ``t03`` and ``t06`` thunder probabilities (%)
``forecast_source``   "NBS" or "GFS"; ``issue_run`` the run time actually used (UTC)

Because the 6-hour amounts are stamped at 00/06/12/18 UTC and cover the 6 hours before, the
records inside a local day cover roughly local 20:00 of the previous day to 20:00 (EDT) or
19:00 (EST) of the day itself. This is the same in every forecast scenario.

County aggregation (:func:`county_weighted`)
--------------------------------------------
Inverse-distance weighted mean (``county_stations.weight``) over the stations of a county. For
each variable and day only stations with a non-null value count and the weights are
renormalized, so a missing station never biases a value toward zero. ``n_stations`` is the
number of station rows present that day.

Leakage rules
-------------
* Day-D weather (``obs_`` / ``fc1_`` / ``fc2_``) is the only same-day information.
* Forecasts come only from runs at or before the cutoff chosen by ``nbm.select_day_ahead``.
* Antecedent precipitation (:func:`antecedent_precip`) and every other trailing window
  (:func:`trailing_sums`) end at ``D - end_lag_days`` (default 2). The day-ahead forecast is
  issued around 13-14 UTC on D-1, so D-1 is not complete then; D-2 is the last full observed
  day. The same lag is used in every scenario so that obs, fc1 and fc2 stay comparable.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

HOURS_PER_RECORD = 3
PRECIP_WINDOW = "6h"


def f_to_c(temp_f: pd.Series) -> pd.Series:
    """Convert degrees Fahrenheit to degrees Celsius."""
    return (temp_f - 32.0) * 5.0 / 9.0


def local_date(ts: pd.Series, tz: Any) -> pd.Series:
    """Naive local calendar day (midnight) of tz-aware timestamps."""
    local = ts.dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()
    return local.astype("datetime64[ns]")


def effective_gust(gust: pd.Series, wind: pd.Series) -> pd.Series:
    """Hourly gust, falling back to the mean wind when no gust was reported."""
    return pd.concat([gust, wind], axis=1).max(axis=1)


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    """Column as float, or an all-NaN series when the product does not carry it."""
    if name in df.columns:
        return df[name].astype("float64")
    return pd.Series(np.nan, index=df.index, dtype="float64")


def _masked_sum(total: pd.Series, count: pd.Series) -> pd.Series:
    """Group sums that stay NaN where no value was present."""
    return total.where(count > 0)


# ----------------------------------------------------------------------------- observations


def obs_station_daily(
    obs_hourly: pd.DataFrame,
    tz: Any,
    gust_thresholds: Sequence[float] = (40, 50),
    cold_c: float = -15.0,
    hot_c: float = 32.0,
) -> pd.DataFrame:
    """Aggregate hourly ASOS rows to one row per station and local day (see module docstring)."""
    h = obs_hourly.sort_values(["station", "valid_time"]).reset_index(drop=True)
    h = h.assign(
        date=local_date(h["valid_time"], tz),
        gust=effective_gust(_col(h, "gust_max_mph"), _col(h, "wind_mean_mph")),
        wind=_col(h, "wind_mean_mph"),
        precip=_col(h, "precip_in"),
        ice=_col(h, "ice_accretion_in"),
        snowd=_col(h, "snowdepth_in"),
        fzra_f=_col(h, "fzra").fillna(0.0),
        temp_c=f_to_c(_col(h, "temp_f")),
    )
    h["cold_f"] = (h["temp_c"] < cold_c).astype("float64")
    h["hot_f"] = (h["temp_c"] > hot_c).astype("float64")
    h["precip_n"] = h["precip"].notna().astype("float64")
    named: dict[str, tuple[str, str]] = {
        "gust_max_mph": ("gust", "max"),
        "wind_max_mph": ("wind", "max"),
        "precip_in": ("precip", "sum"),
        "_precip_n": ("precip_n", "sum"),
        "fzra_hrs": ("fzra_f", "sum"),
        "ice_accretion_in": ("ice", "sum"),
        "temp_min_c": ("temp_c", "min"),
        "temp_max_c": ("temp_c", "max"),
        "cold_hrs": ("cold_f", "sum"),
        "hot_hrs": ("hot_f", "sum"),
        "snowdepth_in": ("snowd", "max"),
        "obs_hours": ("valid_time", "count"),
    }
    for t in gust_thresholds:
        h[f"_g{t}"] = (h["gust"] >= t).astype("float64")
        named[f"gust{_num_name(t)}_hrs"] = (f"_g{t}", "sum")
    daily = h.groupby(["station", "date"]).agg(**named)

    # Largest trailing 6-hour precipitation sum whose window ends inside the day. Time-based so
    # that missing hours and DST days are handled in absolute time.
    rolling = (
        h.set_index("valid_time")
        .groupby(["station", "date"])["precip"]
        .rolling(PRECIP_WINDOW, min_periods=1)
        .sum()
    )
    daily["precip_max6h_in"] = rolling.groupby(level=["station", "date"]).max()
    daily["precip_in"] = _masked_sum(daily["precip_in"], daily.pop("_precip_n"))
    daily["obs_hours"] = daily["obs_hours"].astype("float64")
    order = [
        "gust_max_mph",
        "wind_max_mph",
        *[f"gust{_num_name(t)}_hrs" for t in gust_thresholds],
        "precip_in",
        "precip_max6h_in",
        "fzra_hrs",
        "ice_accretion_in",
        "temp_min_c",
        "temp_max_c",
        "cold_hrs",
        "hot_hrs",
        "snowdepth_in",
        "obs_hours",
    ]
    return daily[order].reset_index()


def _num_name(value: float) -> str:
    """40 -> "40", 42.5 -> "42.5" (used in ``gust{threshold}_hrs`` column names)."""
    return f"{value:g}"


# ----------------------------------------------------------------------------- forecasts


def _fc_value_columns(gust_thresholds: Sequence[float]) -> list[str]:
    """Ordered forecast feature names (without station, date, forecast_source, issue_run)."""
    return [
        "gust_max_mph",
        "wind_max_mph",
        *[f"gust{_num_name(t)}_hrs" for t in gust_thresholds],
        "precip_in",
        "precip_max6h_in",
        "temp_min_c",
        "temp_max_c",
        "cold_hrs",
        "hot_hrs",
        "snow_in",
        "pzr_max",
        "thunder_max",
        "ice_in",
    ]


def _empty_fc_daily(gust_thresholds: Sequence[float]) -> pd.DataFrame:
    data: dict[str, Any] = {
        "station": pd.Series(dtype="str"),
        "date": pd.Series(dtype="datetime64[ns]"),
    }
    data.update({c: pd.Series(dtype="float64") for c in _fc_value_columns(gust_thresholds)})
    data["forecast_source"] = pd.Series(dtype="str")
    data["issue_run"] = pd.Series(dtype="datetime64[ns, UTC]")
    return pd.DataFrame(data)


def fc_station_daily(
    selected: pd.DataFrame,
    tz: Any = None,
    gust_thresholds: Sequence[float] = (40, 50),
    cold_c: float = -15.0,
    hot_c: float = 32.0,
    hours_per_record: int = HOURS_PER_RECORD,
) -> pd.DataFrame:
    """Daily forecast features per station and target day from ``nbm.select_day_ahead`` output.

    ``selected`` must hold ``station``, ``target_date``, ``forecast_source``, ``issue_run`` and
    the NBM variables (absent variables become NaN). ``tz`` is accepted for symmetry with
    :func:`obs_station_daily`; the local day was already assigned by ``select_day_ahead``.
    """
    if selected.empty:
        return _empty_fc_daily(gust_thresholds)
    s = selected
    d = pd.DataFrame(
        {
            "station": s["station"],
            "date": s["target_date"].astype("datetime64[ns]"),
            "forecast_source": s["forecast_source"],
            "issue_run": s["issue_run"],
            "gust": _col(s, "gst_mph"),
            "wind": _col(s, "wsp_mph"),
            "q06": _col(s, "q06_in"),
            "snow": _col(s, "snow_in"),
            "ice": _col(s, "ice_in"),
            "pzr": _col(s, "pzr"),
            "temp_c": f_to_c(_col(s, "tmp_f")),
        }
    )
    d["thunder"] = pd.concat([_col(s, "t03"), _col(s, "t06")], axis=1).max(axis=1)
    d["cold_f"] = (d["temp_c"] < cold_c).astype("float64")
    d["hot_f"] = (d["temp_c"] > hot_c).astype("float64")
    d["gust_n"] = d["gust"].notna().astype("float64")
    d["q06_n"] = d["q06"].notna().astype("float64")
    d["snow_n"] = d["snow"].notna().astype("float64")
    d["ice_n"] = d["ice"].notna().astype("float64")
    named: dict[str, tuple[str, str]] = {
        "gust_max_mph": ("gust", "max"),
        "wind_max_mph": ("wind", "max"),
        "_gust_n": ("gust_n", "sum"),
        "precip_in": ("q06", "sum"),
        "_q06_n": ("q06_n", "sum"),
        "precip_max6h_in": ("q06", "max"),
        "temp_min_c": ("temp_c", "min"),
        "temp_max_c": ("temp_c", "max"),
        "cold_hrs": ("cold_f", "sum"),
        "hot_hrs": ("hot_f", "sum"),
        "snow_in": ("snow", "sum"),
        "_snow_n": ("snow_n", "sum"),
        "pzr_max": ("pzr", "max"),
        "thunder_max": ("thunder", "max"),
        "ice_in": ("ice", "sum"),
        "_ice_n": ("ice_n", "sum"),
        "forecast_source": ("forecast_source", "first"),
        "issue_run": ("issue_run", "first"),
    }
    for t in gust_thresholds:
        d[f"_g{t}"] = (d["gust"] >= t).astype("float64")
        named[f"gust{_num_name(t)}_hrs"] = (f"_g{t}", "sum")
    daily = d.groupby(["station", "date"]).agg(**named)
    daily["precip_in"] = _masked_sum(daily["precip_in"], daily.pop("_q06_n"))
    daily["snow_in"] = _masked_sum(daily["snow_in"], daily.pop("_snow_n"))
    daily["ice_in"] = _masked_sum(daily["ice_in"], daily.pop("_ice_n"))
    gust_n = daily.pop("_gust_n")
    hour_cols = ["cold_hrs", "hot_hrs"] + [f"gust{_num_name(t)}_hrs" for t in gust_thresholds]
    for c in hour_cols:
        daily[c] = daily[c] * hours_per_record
    for t in gust_thresholds:
        col = f"gust{_num_name(t)}_hrs"
        daily[col] = _masked_sum(daily[col], gust_n)
    first = [*_fc_value_columns(gust_thresholds), "forecast_source", "issue_run"]
    return daily[first].reset_index()


# ----------------------------------------------------------------------------- county level


def _county_stations_view(county_stations: pd.DataFrame, key: str) -> pd.DataFrame:
    view = county_stations[["county_fips", key, "weight"]]
    return view.rename(columns={key: "station"})


def county_weighted(
    station_daily: pd.DataFrame,
    county_stations: pd.DataFrame,
    key: str = "station",
    time_col: str = "date",
    value_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Inverse-distance weighted mean per county and ``time_col`` plus ``n_stations``.

    ``key`` names the county_stations column matching ``station_daily["station"]`` ("station" for
    3-char ASOS ids, "icao" for forecast ids). Weights are renormalized per variable and day over
    the stations whose value is not null; a variable with no value at all stays NaN.
    """
    if value_cols is None:
        numeric = station_daily.select_dtypes("number").columns
        value_cols = [c for c in numeric if c not in ("station", time_col)]
    value_cols = list(value_cols)
    merged = station_daily.merge(_county_stations_view(county_stations, key), on="station")
    weight = merged["weight"].to_numpy(dtype="float64")
    vals = merged[value_cols].astype("float64")
    num = vals.fillna(0.0).mul(weight, axis=0)
    den = vals.notna().mul(weight, axis=0)
    keys = [merged["county_fips"], merged[time_col]]
    num_g = num.groupby(keys).sum()
    den_g = den.groupby(keys).sum()
    out = num_g / den_g.where(den_g > 0)
    out["n_stations"] = merged.groupby(keys).size()
    return out.reset_index().sort_values(["county_fips", time_col], ignore_index=True)


def county_forecast_source(
    station_daily: pd.DataFrame, county_stations: pd.DataFrame, key: str = "icao"
) -> pd.DataFrame:
    """Per county and day: "NBS" if every station used NBS, "GFS" if all GFS, else "MIXED"."""
    merged = station_daily.merge(_county_stations_view(county_stations, key), on="station")
    merged = merged.assign(_gfs=(merged["forecast_source"] == "GFS").astype("int64"))
    grouped = merged.groupby(["county_fips", "date"])["_gfs"].agg(["sum", "size"]).reset_index()
    source = np.where(
        grouped["sum"] == 0, "NBS", np.where(grouped["sum"] == grouped["size"], "GFS", "MIXED")
    )
    return grouped.assign(forecast_source=source)[["county_fips", "date", "forecast_source"]]


# ----------------------------------------------------------------------------- trailing windows


def trailing_sums(
    df: pd.DataFrame,
    value_col: str,
    windows: Sequence[int],
    end_lag_days: int,
    name_fmt: str,
    key: str = "county_fips",
    date_col: str = "date",
) -> pd.DataFrame:
    """Sums of ``value_col`` over the ``n`` days ending at ``D - end_lag_days`` (inclusive).

    Each county is put on a complete daily calendar (missing days are NaN and skipped). A window
    with no value at all is NaN; early windows are partial. The row for day ``D`` therefore uses
    only days ``<= D - end_lag_days``. The calendar extends ``end_lag_days`` past the last
    day so that days just after the data end still get a value. Output columns are ``key``,
    ``date_col`` and one column
    per window named ``name_fmt.format(n=n)``.
    """
    parts = []
    for county, g in df.groupby(key):
        series = g.set_index(date_col)[value_col].astype("float64").sort_index()
        series = series.groupby(level=0).sum(min_count=1)
        end = series.index.max() + pd.Timedelta(
            days=end_lag_days
        )  # days D whose window ends at max
        series = series.reindex(pd.date_range(series.index.min(), end, freq="D"))
        frame = pd.DataFrame({key: county, date_col: series.index})
        for n in windows:
            summed = series.rolling(int(n), min_periods=1).sum().shift(end_lag_days)
            frame[name_fmt.format(n=n)] = summed.to_numpy()
        parts.append(frame)
    names = [name_fmt.format(n=n) for n in windows]
    if not parts:
        empty = {key: pd.Series(dtype="str"), date_col: pd.Series(dtype="datetime64[ns]")}
        empty.update({n: pd.Series(dtype="float64") for n in names})
        return pd.DataFrame(empty)
    out = pd.concat(parts, ignore_index=True)
    out[date_col] = out[date_col].astype("datetime64[ns]")
    return out


def antecedent_precip(
    obs_county_daily: pd.DataFrame,
    days: Sequence[int] = (3, 7),
    end_lag_days: int = 2,
    precip_col: str = "precip_in",
) -> pd.DataFrame:
    """Observed precipitation totals over the ``n`` days ending at ``D - end_lag_days``.

    Columns ``precip_{n}d_in``. With the default lag of 2 the 3-day value for D covers D-4..D-2.
    D-1 is excluded because the day-ahead forecast is issued around 13-14 UTC on D-1, before
    that day is complete; the same lag is used in every scenario (obs, fc1, fc2).
    """
    return trailing_sums(
        obs_county_daily, precip_col, days, end_lag_days, name_fmt="precip_{n}d_in"
    )
