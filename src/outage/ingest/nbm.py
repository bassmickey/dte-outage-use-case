"""Forecast weather: National Blend of Models (NBS) text guidance via the IEM MOS archive.

Source
------
``https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py`` (``?help`` lists the arguments;
they are read and logged at runtime before the first bulk request). Accepted arguments probed
on 2026-12-13: ``model`` (required), ``station`` (required, 4-char ICAO), ``sts`` and ``ets``
(window on the model RUN time, both inclusive, e.g. ``2024-07-01T00:00Z``) or the split
``year1/month1/day1/hour1`` + ``year2/...`` fields, and ``format`` (csv, json or excel).
One request returns every run issued inside the window with all of its forecast hours, so a
whole calendar year for one station comes back complete in a single request (about 4.7 MB,
1460 runs, 23 rows each, ~2.5 s); ``nbm.window: month`` (default) or ``year`` selects the size.
The per-run JSON endpoint (``nbm.json_url``, ``runtime=`` argument) carries the same fields and
is only a manual fallback; this module does not call it.

Raw files (CSV exactly as served)
---------------------------------
``data/raw/weather/nbm/{ICAO}_{yyyymm}.csv`` (``{ICAO}_{yyyy}.csv`` in year mode) for NBS and
``{ICAO}_{period}_gfs.csv`` for the GFS MOS fallback, used when NBS returns a header-only file
for that station window. Existing files are skipped, so every run is resumable.

Raw columns (NBS, July 2024; ``runtime`` and ``ftime`` are naive UTC text
``YYYY-MM-DD HH:MM:SS``; runs have 23 rows, 3-hourly, lead 5 to 71 h)::

    runtime ftime model tmp(degF) dpt(degF) wdr(deg) wsp(kt) p06(%) p12(%) q06(0.01 in)
    q12(0.01 in) t06_1(%) t06_2(%) t12_1(%) t12_2(%) cig vis sky(%) gst(kt) t03(%) pzr(%)
    psn(%) ppl(%) pra(%) s06(0.1 in) slv i06(0.01 in) lcb station dur mht twd tws hid sol txn
    xnd tsd dsd ssd gsd ifc ifv wsd

Older files have fewer columns (2019 has 28: no ``t06_*``, ``pzr`` present), 2026 files add
``wbg`` and a text ``t06``; parsing is by column name and absent columns become NaN. ``p06``,
``q06``, ``s06``, ``i06`` and ``t06_*`` exist only at 00/06/12/18 UTC valid times (6-hour
quantities, valid for the 6 hours ending then); ``p12``/``q12``/``t12_*`` only at 00 and 12 UTC.
GFS MOS has no gust, no ``pzr`` and no ``t03``; its ``q06`` is a category (0 to 6), mapped to
the bin mid-point in inches (``GFS_Q06_INCHES``).

Normalized table (``data/processed/forecast_hourly.parquet``, contract ``forecast_hourly``)
-------------------------------------------------------------------------------------------
``station`` (4-char ICAO), ``run_time`` and ``valid_time`` (tz-aware UTC), ``lead_hours``
(valid minus run), ``forecast_source`` ("NBS" | "GFS") and the variables below (float32, NaN
when the product does not carry them):

* ``tmp_f``, ``dpt_f`` degF; ``wdr_deg`` degrees; ``sky_pct`` percent
* ``wsp_mph``, ``gst_mph`` = knots x 1.15078 (miles per hour)
* ``p06``, ``p12`` precipitation probability %; ``q06_in``, ``q12_in`` liquid amount in
  inches (NBS hundredths of an inch / 100)
* ``t03`` 3-hour thunder probability %; ``t06`` 6-hour thunder probability % (NBS reports a
  first-period value in ``t06_1`` and later periods in ``t06_2``; GFS reports both; ``t06`` is
  the larger of the two present values)
* ``pzr`` freezing rain, ``psn`` snow, ``ppl`` sleet, ``pra`` rain: probability of type %
* ``snow_in`` 6-hour snow amount in inches (NBS ``s06`` is tenths of an inch / 10) and
  ``ice_in`` 6-hour ice accretion in inches (``i06`` hundredths / 100)

Run-hour eras (``nbs_run_hours``)
---------------------------------
0/7/12/19 UTC before 2020-02-26, 1/7/13/19 UTC from 2020-02-26 to 2026-05-04 and 0/6/12/18 UTC
from 2026-05-05 (the plan says 25 Feb 2020; the archive shows the old hours still on 25 Feb
and the first 01 UTC run on 26 Feb). Around 2026-05-05 the archive also holds extra hourly
runs. Selection never assumes the eras: it uses the runs that exist in the data.

No look-ahead rule (``select_day_ahead``)
-----------------------------------------
For a local (America/Detroit) target day D, the lead-1 forecast is the LATEST run with
``run_time <= (D - 1 day) at 13:00 UTC`` (lead 2 uses D - 2). A run issued after the cutoff is
never eligible, a missing run falls back to the previous existing one, runs older than
``max_run_age_hours`` before the cutoff are not used, and NBS is preferred over GFS whenever
both have an eligible run. The chosen run supplies every valid time inside local day D
(DST-aware). The cutoff is compared with the model cycle time (``runtime``); the guidance is
published a little later, so a stricter reading of "available at 13:00 UTC" would use
``cutoff_hour_utc=14`` for the 13 UTC cycle, which selects the same runs in the 2020-2026 era.
"""

from __future__ import annotations

import logging
import re
import time
from calendar import monthrange
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from outage.config import Config
from outage.contracts import write_table
from outage.net import (
    DownloadError,
    DownloadResult,
    download_file,
    make_session,
    request_with_retry,
)

log = logging.getLogger(__name__)

NBS = "NBS"
GFS = "GFS"
KT_TO_MPH = 1.15078

# (first day of era, UTC run hours). The first entry applies before the second start date.
_OLD_HOURS = (0, 7, 12, 19)
_ERAS: tuple[tuple[date, tuple[int, ...]], ...] = (
    (date(2020, 2, 26), (1, 7, 13, 19)),
    (date(2026, 5, 5), (0, 6, 12, 18)),
)

# GFS MOS Q06 category -> mid-point of the liquid-equivalent bin in inches.
GFS_Q06_INCHES = {0: 0.0, 1: 0.05, 2: 0.17, 3: 0.37, 4: 0.75, 5: 1.5, 6: 2.5}

VARIABLES = (
    "tmp_f",
    "dpt_f",
    "wdr_deg",
    "wsp_mph",
    "gst_mph",
    "sky_pct",
    "p06",
    "p12",
    "q06_in",
    "q12_in",
    "t03",
    "t06",
    "pzr",
    "psn",
    "ppl",
    "pra",
    "snow_in",
    "ice_in",
)
KEY_COLUMNS = ("station", "run_time", "valid_time", "lead_hours", "forecast_source")
EXPECTED_ARGS = ("model", "station", "sts", "ets", "format")


# ----------------------------------------------------------------------------- run hours


def _as_date(value: Any) -> date:
    if isinstance(value, datetime):  # also pd.Timestamp
        return value.date()
    if isinstance(value, date):
        return value
    return pd.Timestamp(value).date()


def nbs_run_hours(day: Any) -> tuple[int, ...]:
    """UTC cycle hours at which NBS runs were issued on calendar ``day`` (spec 4.6)."""
    d = _as_date(day)
    hours = _OLD_HOURS
    for start, era_hours in _ERAS:
        if d >= start:
            hours = era_hours
    return hours


def cutoff_time(
    target_day: Any,
    lead_days: int = 1,
    tz: str | ZoneInfo = "America/Detroit",
    cutoff_hour_utc: int = 13,
) -> pd.Timestamp:
    """Latest permitted run time (UTC) for local target day ``target_day``.

    It is the local day ``D - lead_days`` at ``cutoff_hour_utc``:00 UTC. A tz-aware
    ``target_day`` is first converted to ``tz`` to find its local calendar day.
    """
    if isinstance(target_day, pd.Timestamp) and target_day.tzinfo is not None:
        zone = ZoneInfo(tz) if isinstance(tz, str) else tz
        target_day = target_day.tz_convert(zone)
    day = pd.Timestamp(_as_date(target_day)) - pd.Timedelta(days=int(lead_days))
    return (day + pd.Timedelta(hours=int(cutoff_hour_utc))).tz_localize("UTC")


# ----------------------------------------------------------------------------- selection


def select_day_ahead(
    forecast_df: pd.DataFrame,
    lead_days: int = 1,
    tz: str | ZoneInfo = "America/Detroit",
    cutoff_hour_utc: int = 13,
    max_run_age_hours: float | None = 24.0,
) -> pd.DataFrame:
    """Day-ahead (lead 1) or two-day-ahead (lead 2) forecast per station and local day.

    For every station and local target day D present in ``valid_time`` this keeps the rows of
    the latest run with ``run_time <= cutoff_time(D, lead_days, tz, cutoff_hour_utc)`` among the
    runs that exist in ``forecast_df`` and cover D (NBS preferred over GFS), restricted to the
    valid times inside local day D. Adds ``target_date`` (naive local date) and ``issue_run``
    (the chosen run time). Runs issued after the cutoff are never used; runs more than
    ``max_run_age_hours`` older than the cutoff are skipped (``None`` disables that limit).
    """
    zone = ZoneInfo(tz) if isinstance(tz, str) else tz
    df = forecast_df.reset_index(drop=True)
    if df.empty:
        return df.assign(
            target_date=pd.Series(dtype="datetime64[ns]"),
            issue_run=pd.Series(dtype="datetime64[ns, UTC]"),
        )
    target = df["valid_time"].dt.tz_convert(zone).dt.normalize().dt.tz_localize(None)
    df = df.assign(target_date=target)

    runs = df[["station", "forecast_source", "run_time", "target_date"]].drop_duplicates()
    cutoffs = {
        d: cutoff_time(d, lead_days, zone, cutoff_hour_utc) for d in runs["target_date"].unique()
    }
    runs = runs.assign(cutoff=runs["target_date"].map(cutoffs))
    eligible = runs[runs["run_time"] <= runs["cutoff"]]
    if max_run_age_hours is not None:
        floor = eligible["cutoff"] - pd.Timedelta(hours=max_run_age_hours)
        eligible = eligible[eligible["run_time"] >= floor]
    eligible = eligible.assign(_not_nbs=(eligible["forecast_source"] != NBS).astype(int))
    best = (
        eligible.sort_values(
            ["station", "target_date", "_not_nbs", "run_time"],
            ascending=[True, True, True, False],
        )
        .drop_duplicates(["station", "target_date"])
        .loc[:, ["station", "target_date", "forecast_source", "run_time", "cutoff"]]
    )
    out = df.merge(best, on=["station", "target_date", "forecast_source", "run_time"], how="inner")
    assert (out["run_time"] <= out["cutoff"]).all(), "run issued after the cutoff was selected"
    out = out.drop(columns="cutoff").assign(issue_run=out["run_time"])
    return out.sort_values(["station", "target_date", "valid_time"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- parsing


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(float("nan"), index=df.index, dtype="float64")


def _empty_table() -> pd.DataFrame:
    cols: dict[str, Any] = {
        "station": pd.Series(dtype="str"),
        "run_time": pd.Series(dtype="datetime64[ns, UTC]"),
        "valid_time": pd.Series(dtype="datetime64[ns, UTC]"),
        "lead_hours": pd.Series(dtype="float64"),
        "forecast_source": pd.Series(dtype="str"),
    }
    cols.update({v: pd.Series(dtype="float32") for v in VARIABLES})
    return pd.DataFrame(cols)


def mos_file_has_data(path: Path) -> bool:
    """True when ``path`` is a MOS CSV with a ``runtime`` header and at least one data row."""
    try:
        with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
            header = fh.readline()
            if not header.startswith("runtime"):
                return False
            return any(line.strip() for line in fh)
    except OSError:
        return False


def parse_mos_csv(path: Path, source: str = NBS) -> pd.DataFrame:
    """Read one raw IEM MOS CSV into the normalized layout (see the module docstring)."""
    if not mos_file_has_data(path):
        return _empty_table()
    raw = pd.read_csv(path, encoding="utf-8", low_memory=False)
    if "ftime" not in raw.columns or "station" not in raw.columns:
        log.warning("%s: no ftime/station columns, skipped", path)
        return _empty_table()
    run_time = pd.to_datetime(raw["runtime"], utc=True).astype("datetime64[ns, UTC]")
    valid_time = pd.to_datetime(raw["ftime"], utc=True).astype("datetime64[ns, UTC]")
    t06 = pd.concat([_num(raw, "t06_1"), _num(raw, "t06_2")], axis=1).max(axis=1)
    q06 = _num(raw, "q06")
    q12 = _num(raw, "q12")
    if source == GFS:  # categories, not hundredths of an inch
        q06 = q06.map(GFS_Q06_INCHES)
        q12 = q12.map(GFS_Q06_INCHES)
    else:
        q06, q12 = q06 / 100.0, q12 / 100.0
    out = pd.DataFrame(
        {
            "station": raw["station"].astype("str").str.strip().str.upper(),
            "run_time": run_time,
            "valid_time": valid_time,
            "lead_hours": (valid_time - run_time).dt.total_seconds() / 3600.0,
            "forecast_source": source,
            "tmp_f": _num(raw, "tmp"),
            "dpt_f": _num(raw, "dpt"),
            "wdr_deg": _num(raw, "wdr"),
            "wsp_mph": _num(raw, "wsp") * KT_TO_MPH,
            "gst_mph": _num(raw, "gst") * KT_TO_MPH,
            "sky_pct": _num(raw, "sky"),
            "p06": _num(raw, "p06"),
            "p12": _num(raw, "p12"),
            "q06_in": q06,
            "q12_in": q12,
            "t03": _num(raw, "t03"),
            "t06": t06,
            "pzr": _num(raw, "pzr"),
            "psn": _num(raw, "psn"),
            "ppl": _num(raw, "ppl"),
            "pra": _num(raw, "pra"),
            "snow_in": _num(raw, "s06") / 10.0,
            "ice_in": _num(raw, "i06") / 100.0,
        }
    )
    out["forecast_source"] = out["forecast_source"].astype("str")
    out[list(VARIABLES)] = out[list(VARIABLES)].astype("float32")
    return out


def build_forecast_table(raw_dir: Path) -> pd.DataFrame:
    """Parse every raw MOS CSV under ``raw_dir`` and return the de-duplicated table."""
    frames = []
    for path in sorted(Path(raw_dir).glob("*.csv")):
        source = GFS if path.stem.endswith("_gfs") else NBS
        part = parse_mos_csv(path, source)
        if not part.empty:
            frames.append(part)
    if not frames:
        return _empty_table()
    df = pd.concat(frames, ignore_index=True)
    df["forecast_source"] = df["forecast_source"].astype("str")
    # NBS rows sort first, so keep="first" prefers NBS if a key ever appears twice.
    df = df.sort_values("forecast_source", key=lambda s: s.ne(NBS), kind="stable")
    df = df.drop_duplicates(["station", "run_time", "valid_time", "forecast_source"])
    return df.sort_values(["station", "run_time", "valid_time"]).reset_index(drop=True)


def missing_variables(df: pd.DataFrame) -> list[str]:
    """Variables that are entirely NaN in ``df``."""
    return [v for v in VARIABLES if v not in df.columns or df[v].isna().all()]


# ----------------------------------------------------------------------------- download


def probe_help(session: Any, url: str, **retry: Any) -> list[str]:
    """Fetch ``mos.py?help`` and return the accepted argument names (logged at INFO)."""
    try:
        resp = request_with_retry(session, f"{url}?help", **retry)
    except DownloadError as exc:
        log.warning(
            "could not read %s?help (%s); continuing with the documented arguments", url, exc
        )
        return []
    names = re.findall(r"<tr><td>(\w+)</td>\s*<td>([^<]*)</td>", resp.text)
    args = [name for name, _ in names]
    log.info("mos.py accepts: %s", ", ".join(f"{n} ({t.strip()})" for n, t in names))
    missing = [a for a in EXPECTED_ARGS if a not in args]
    if args and missing:
        log.warning("mos.py help does not list expected arguments: %s", missing)
    return args


def normalize_station(code: str) -> str:
    """4-char ICAO from a 3- or 4-character ID (``DTW`` -> ``KDTW``)."""
    code = str(code).strip().upper()
    return code if len(code) == 4 else "K" + code


def stations_from_cfg(cfg: Config, stations: list[str] | None = None) -> list[str]:
    """Unique ICAO IDs in ``county_stations.parquet``, optionally filtered by ``stations``."""
    path = cfg.processed / "county_stations.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found: run `python -m outage download-weather` (station selection) first"
        )
    icao = pd.read_parquet(path, columns=["icao"])["icao"].dropna()
    found = sorted({normalize_station(c) for c in icao})
    if stations:
        wanted = {normalize_station(s) for s in stations}
        for missing in sorted(wanted - set(found)):
            log.warning("station %s is not in county_stations.parquet, skipped", missing)
        found = [s for s in found if s in wanted]
    return found


def make_windows(
    start: str | date, end: str | date, mode: str = "month", years: list[int] | None = None
) -> list[tuple[str, str, str]]:
    """Request windows ``(label, sts, ets)`` covering ``start``..``end`` inclusive (UTC days).

    ``label`` is ``yyyymm`` (month mode) or ``yyyy`` (year mode). ``sts``/``ets`` are the
    run-time bounds in the ``YYYY-MM-DDTHH:MMZ`` form mos.py accepts; ``ets`` is inclusive.
    """
    if mode not in {"month", "year"}:
        raise ValueError(f"nbm.window must be 'month' or 'year', got {mode!r}")
    first, last = _as_date(start), _as_date(end)
    wanted = set(years) if years else None
    out: list[tuple[str, str, str]] = []
    for year in range(first.year, last.year + 1):
        if wanted is not None and year not in wanted:
            continue
        months = [None] if mode == "year" else range(1, 13)
        for month in months:
            lo = date(year, month or 1, 1)
            hi = date(year, month or 12, monthrange(year, month or 12)[1])
            lo, hi = max(lo, first), min(hi, last)
            if lo > hi:
                continue
            label = f"{year}" if month is None else f"{year}{month:02d}"
            out.append((label, f"{lo:%Y-%m-%d}T00:00Z", f"{hi:%Y-%m-%d}T23:59Z"))
    return out


def _fetch(
    cfg: Config, session: Any, url: str, station: str, model: str, window: tuple[str, str, str]
) -> DownloadResult:
    label, sts, ets = window
    suffix = "_gfs" if model == GFS else ""
    dest = cfg.raw / "weather" / "nbm" / f"{station}_{label}{suffix}.csv"
    params = {"station": station, "model": model, "sts": sts, "ets": ets, "format": "csv"}
    # The query is part of the URL (not ``params=``) so failures are logged with the full URL.
    full_url = requests.Request("GET", url, params=params).prepare().url or url
    return download_file(
        full_url,
        dest,
        session=session,
        max_attempts=int(cfg.get("network.max_attempts", 6)),
        backoff_base=float(cfg.get("network.backoff_base_s", 2.0)),
        timeout=float(cfg.get("network.timeout_s", 60)),
        failure_log=cfg.logs_dir / "failed_downloads.tsv",
    )


def run(
    cfg: Config, years: list[int] | None = None, stations: list[str] | None = None
) -> dict[str, Any]:
    """Download NBS (GFS where NBS is empty) per station window, then build the parquet."""
    nbm = cfg.get("nbm")
    icaos = stations_from_cfg(cfg, stations)
    windows = make_windows(nbm["start"], nbm["end"], nbm.get("window", "month"), years)
    sleep_s = float(nbm.get("sleep_s", 2.0))
    url, model, fallback = nbm["url"], nbm.get("model", NBS), nbm.get("fallback_model", GFS)
    raw_dir = cfg.raw / "weather" / "nbm"
    stats = {"requests": 0, "downloaded": 0, "skipped": 0, "failed": 0, "gfs_fallback": 0}
    failed: list[str] = []

    def pause() -> None:
        if sleep_s > 0:
            time.sleep(sleep_s)

    def handle(result: DownloadResult) -> None:
        stats[result.status] += 1
        if result.status == "failed":
            failed.append(result.url)
        if result.status != "skipped":
            stats["requests"] += 1
            pause()

    session = make_session(cfg.get("network.user_agent", "outage-outlook/0.1 (research demo)"))
    try:
        args = probe_help(session, url, max_attempts=2, backoff_base=1.0)
        pause()
        for station in icaos:
            for window in windows:
                result = _fetch(cfg, session, url, station, model, window)
                handle(result)
                if result.ok and not mos_file_has_data(result.path):
                    log.info("%s %s: no %s data, using %s", station, window[0], model, fallback)
                    stats["gfs_fallback"] += 1
                    handle(_fetch(cfg, session, url, station, fallback, window))
    finally:
        session.close()

    out_path = cfg.processed / "forecast_hourly.parquet"
    summary: dict[str, Any] = {
        "stations": len(icaos),
        "windows": len(windows),
        "help_args": args,
        "failed_urls": failed,
        "forecast_path": str(out_path),
        **stats,
    }
    summary.update(build_outputs(out_path, raw_dir, force=stats["downloaded"] > 0))
    return summary


def build_outputs(out_path: Path, raw_dir: Path, force: bool = False) -> dict[str, Any]:
    """(Re)build ``forecast_hourly.parquet`` from the raw files unless it is already current."""
    files = sorted(raw_dir.glob("*.csv")) if raw_dir.is_dir() else []
    if not files:
        log.warning("no raw NBM files under %s; forecast_hourly.parquet not written", raw_dir)
        return {"rows": 0, "built": False, "missing_variables": list(VARIABLES)}
    newest = max(p.stat().st_mtime for p in files)
    if not force and out_path.is_file() and out_path.stat().st_mtime >= newest:
        log.info("%s is up to date", out_path)
        return {"rows": None, "built": False, "missing_variables": []}
    df = build_forecast_table(raw_dir)
    missing = missing_variables(df)
    if missing:
        log.warning("forecast variables missing from every file: %s", ", ".join(missing))
    write_table(df, out_path, "forecast_hourly")
    log.info("wrote %s (%d rows, %d stations)", out_path, len(df), df["station"].nunique())
    return {"rows": len(df), "built": True, "missing_variables": missing}
