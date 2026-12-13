"""ASOS/METAR hourly observations from the Iowa Environmental Mesonet (IEM) CGI service.

``run`` reads the 3-character ASOS station IDs from ``processed/county_stations.parquet`` and
requests one CSV per station and calendar year, one request at a time with a pause between
requests (the service throttles per IP and answers 503 under load). Each raw CSV is converted to
hourly UTC rows and cached in ``interim/asos``; all cached rows are then written to
``processed/obs_hourly.parquet``.

Hourly conversion:

* ``gust_max_mph``: larger of ``gust`` and ``peak_wind_gust`` (knots) times 1.15078.
* ``wind_mean_mph``: mean of ``sknt`` (knots) times 1.15078.
* ``precip_in``: maximum ``p01i`` in the hour. METAR ``p01i`` is the precipitation accumulated
  since the previous report, so the hourly maximum approximates the hour total. A trace ("T")
  becomes 0.0001 inch.
* ``fzra``: 1 when any ``wxcodes`` token contains ``FZRA`` or ``FZDZ``, else 0.
* ``ice_accretion_in``, ``snowdepth_in``: hourly maximum. ``temp_f``, ``dewpoint_f``: mean.

Hours without observations are absent. Missing values (``missing=empty``) stay null.
"""

from __future__ import annotations

import html
import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from outage.config import Config, parse_list, parse_years
from outage.contracts import read_table, write_table
from outage.net import DownloadError, download_file, make_session, request_with_retry

log = logging.getLogger(__name__)

KNOTS_TO_MPH = 1.15078
TRACE_IN = 0.0001
FREEZING_PATTERN = "FZRA|FZDZ"
RAW_VARIABLES = (
    "tmpf",
    "dwpf",
    "relh",
    "drct",
    "sknt",
    "gust",
    "peak_wind_gust",
    "p01i",
    "ice_accretion_1hr",
    "snowdepth",
)
OBS_COLUMNS = (
    "station",
    "valid_time",
    "gust_max_mph",
    "wind_mean_mph",
    "precip_in",
    "fzra",
    "ice_accretion_in",
    "temp_f",
    "dewpoint_f",
    "snowdepth_in",
)
_HELP_FIELD = re.compile(
    r"(?m)^[ \t]*([a-z][a-z0-9_]*)\s+(?:array|boolean|string|integer|Multi-Params)\b"
)


def normalize_station(value: Any) -> str:
    """Return the 3-character ASOS ID: ``KDTW`` and ``DTW`` both become ``DTW``."""
    code = str(value).strip().upper()
    if len(code) == 4 and code.startswith("K"):
        return code[1:]
    return code


def parse_help_parameters(text: str) -> list[str]:
    """Extract the CGI argument names from the IEM help page HTML."""
    plain = html.unescape(
        re.sub(r"<[^>]+>", "\n", re.sub(r"(?is)<(script|style).*?</\1>", "", text))
    )
    return list(dict.fromkeys(_HELP_FIELD.findall(plain)))


def _request_params(cfg: Config, station: str, year: int) -> list[tuple[str, str]]:
    """Query for one station and one calendar year (UTC, CSV, missing values empty)."""
    params: list[tuple[str, str]] = [("station", station)]
    params += [("data", var) for var in cfg.get("asos.variables")]
    params += [("report_type", str(kind)) for kind in cfg.get("asos.report_types")]
    params += [
        ("year1", str(year)),
        ("month1", "1"),
        ("day1", "1"),
        ("year2", str(year + 1)),
        ("month2", "1"),
        ("day2", "1"),
        ("tz", "Etc/UTC"),
        ("format", "onlycomma"),
        ("latlon", "yes"),
        ("missing", "empty"),
    ]
    return params


def _raw_path(cfg: Config, station: str, year: int) -> Path:
    return cfg.raw / "weather" / "asos" / f"{station}_{year}.csv"


def _cache_path(cfg: Config, station: str, year: int) -> Path:
    return cfg.interim / "asos" / f"{station}_{year}.parquet"


def _numeric(series: pd.Series) -> pd.Series:
    """Text to float: trace "T" becomes 0.0001, blanks and "M" become NaN."""
    text = series.map(lambda v: TRACE_IN if isinstance(v, str) and v.strip() == "T" else v)
    return pd.to_numeric(text, errors="coerce").astype("float64")


def _empty_observations() -> pd.DataFrame:
    columns: dict[str, pd.Series] = {
        "station": pd.Series(dtype="str"),
        "valid_time": pd.Series(dtype="datetime64[ns, UTC]"),
    }
    for col in RAW_VARIABLES:
        columns[col] = pd.Series(dtype="float64")
    columns["wxcodes"] = pd.Series(dtype="str")
    return pd.DataFrame(columns)


def _empty_hourly() -> pd.DataFrame:
    columns: dict[str, pd.Series] = {
        "station": pd.Series(dtype="str"),
        "valid_time": pd.Series(dtype="datetime64[ns, UTC]"),
    }
    for col in OBS_COLUMNS[2:]:
        columns[col] = pd.Series(dtype="int64" if col == "fzra" else "float64")
    return pd.DataFrame(columns)[list(OBS_COLUMNS)]


def parse_asos(path: Path) -> pd.DataFrame:
    """Read one IEM CSV into one row per observation.

    Output columns: ``station``, ``valid_time`` (UTC), the numeric variables as float64 (NaN when
    absent or blank) and ``wxcodes`` (empty string when blank). A file with no header yields an
    empty frame with those columns.
    """
    try:
        raw = pd.read_csv(Path(path), dtype=str, encoding="utf-8")
    except pd.errors.EmptyDataError:
        return _empty_observations()
    missing = [col for col in ("station", "valid") if col not in raw.columns]
    if missing:
        raise ValueError(f"{Path(path).name} has no {missing} column(s): {list(raw.columns)}")
    raw = raw.reindex(columns=["station", "valid", *RAW_VARIABLES, "wxcodes"])
    obs = pd.DataFrame(
        {
            "station": raw["station"].str.strip(),
            "valid_time": pd.to_datetime(
                raw["valid"].str.strip(), format="ISO8601", utc=True, errors="coerce"
            ),
        }
    )
    for col in RAW_VARIABLES:
        obs[col] = _numeric(raw[col])
    obs["wxcodes"] = raw["wxcodes"].fillna("")
    return obs.dropna(subset=["valid_time"]).reset_index(drop=True)


def to_hourly(obs: pd.DataFrame) -> pd.DataFrame:
    """Aggregate observations to one row per station and UTC hour (see module docstring)."""
    if obs.empty:
        return _empty_hourly()
    work = pd.DataFrame(
        {
            "station": obs["station"],
            "valid_time": obs["valid_time"].dt.floor("h"),
            "gust_kt": obs[["gust", "peak_wind_gust"]].max(axis=1),
            "sknt": obs["sknt"],
            "p01i": obs["p01i"],
            "ice_accretion_1hr": obs["ice_accretion_1hr"],
            "tmpf": obs["tmpf"],
            "dwpf": obs["dwpf"],
            "snowdepth": obs["snowdepth"],
            "fzra": obs["wxcodes"].str.contains(FREEZING_PATTERN, regex=True).astype("int64"),
        }
    )
    hourly = (
        work.groupby(["station", "valid_time"], sort=True)
        .agg(
            gust_max_mph=("gust_kt", "max"),
            wind_mean_mph=("sknt", "mean"),
            precip_in=("p01i", "max"),
            fzra=("fzra", "max"),
            ice_accretion_in=("ice_accretion_1hr", "max"),
            temp_f=("tmpf", "mean"),
            dewpoint_f=("dwpf", "mean"),
            snowdepth_in=("snowdepth", "max"),
        )
        .reset_index()
    )
    hourly["gust_max_mph"] = hourly["gust_max_mph"] * KNOTS_TO_MPH
    hourly["wind_mean_mph"] = hourly["wind_mean_mph"] * KNOTS_TO_MPH
    return hourly[list(OBS_COLUMNS)]


def _resolve_years(cfg: Config, years: Any) -> list[int]:
    if years is None:
        years = cfg.get("years.weather")
    if isinstance(years, str):
        return parse_years(years)
    return sorted({int(y) for y in years})


def _resolve_stations(cfg: Config, stations: Any) -> list[str]:
    path = cfg.processed / "county_stations.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found: run `python -m outage download-weather` first "
            "to build the county-to-station map"
        )
    table = read_table(path, "county_stations")
    known = sorted({normalize_station(s) for s in table["station"]})
    if stations is None:
        return known
    if isinstance(stations, str):
        stations = parse_list(stations) or []
    wanted = sorted({normalize_station(s) for s in stations})
    absent = [s for s in wanted if s not in known]
    if absent:
        log.warning("requested ASOS stations not in county_stations.parquet: %s", absent)
    return [s for s in wanted if s in known]


def _log_help_parameters(
    cfg: Config, session: requests.Session, sleep: Callable[[float], None]
) -> None:
    """Log the CGI parameter names from the help page. Never fails the run."""
    try:
        resp = request_with_retry(
            session,
            f"{cfg.get('asos.url')}?help",
            max_attempts=cfg.get("network.max_attempts"),
            backoff_base=cfg.get("network.backoff_base_s"),
            timeout=cfg.get("network.timeout_s"),
            sleep=sleep,
        )
        names = parse_help_parameters(resp.text)
    except (DownloadError, requests.RequestException) as exc:
        log.warning("could not read the IEM ASOS help page (%s); continuing", exc)
        return
    log.info("IEM ASOS help page parameters: %s", ", ".join(names) or "(none parsed)")


def _ensure_raw(
    cfg: Config,
    session: requests.Session,
    station: str,
    year: int,
    sleep: Callable[[float], None],
) -> bool:
    """Download the station-year CSV unless it exists. Returns True when the file is present."""
    dest = _raw_path(cfg, station, year)
    if dest.exists():
        return True
    result = download_file(
        cfg.get("asos.url"),
        dest,
        session=session,
        params=_request_params(cfg, station, year),
        max_attempts=cfg.get("network.max_attempts"),
        backoff_base=cfg.get("network.backoff_base_s"),
        timeout=cfg.get("network.timeout_s"),
        sleep=sleep,
        failure_log=cfg.logs_dir / "failed_downloads.tsv",
    )
    sleep(float(cfg.get("asos.sleep_s")))
    return result.ok


def run(
    cfg: Config,
    years: Any = None,
    stations: Any = None,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Download, convert and merge ASOS observations for the county stations and years."""
    station_ids = _resolve_stations(cfg, stations)
    year_list = _resolve_years(cfg, years)
    pause_s = float(cfg.get("asos.sleep_s"))
    session = make_session(cfg.get("network.user_agent"))
    counts = {"files": 0, "failed": 0}
    rows_by_station = dict.fromkeys(station_ids, 0)
    try:
        _log_help_parameters(cfg, session, sleep)
        sleep(pause_s)
        for station in station_ids:
            for year in year_list:
                cache = _cache_path(cfg, station, year)
                if cache.exists():
                    hourly = read_table(cache, "obs_hourly")
                elif not _ensure_raw(cfg, session, station, year, sleep):
                    counts["failed"] += 1
                    continue
                else:
                    raw = _raw_path(cfg, station, year)
                    try:
                        hourly = to_hourly(parse_asos(raw))
                    except ValueError as exc:
                        log.error(
                            "could not parse %s (%s); deleting it so it is re-downloaded", raw, exc
                        )
                        raw.unlink(missing_ok=True)
                        counts["failed"] += 1
                        continue
                    write_table(hourly, cache, "obs_hourly")
                counts["files"] += 1
                rows_by_station[station] += len(hourly)
    finally:
        session.close()

    stations_without_data = [s for s, n in rows_by_station.items() if n == 0]
    for station in stations_without_data:
        log.warning("no ASOS observations for station %s in the requested years", station)

    caches = sorted((cfg.interim / "asos").glob("*.parquet"))
    frames = [read_table(p, "obs_hourly") for p in caches]
    frames = [f for f in frames if len(f)]
    merged = (pd.concat(frames, ignore_index=True) if frames else _empty_hourly()).sort_values(
        ["station", "valid_time"], ignore_index=True
    )
    write_table(merged, cfg.processed / "obs_hourly.parquet", "obs_hourly")
    log.info(
        "ASOS: %d station-years ok, %d failed, %d hourly rows",
        counts["files"],
        counts["failed"],
        len(merged),
    )
    return {
        "files": counts["files"],
        "failed": counts["failed"],
        "rows": len(merged),
        "stations_without_data": stations_without_data,
    }
