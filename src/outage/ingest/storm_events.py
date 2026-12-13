"""NOAA Storm Events ingest: Michigan "details" files, one per year.

Purpose: map overlays and naming notable storms in the app only. Storm Events are written
after the fact, so they are never model features (CLAUDE.md data rules).

Flow: read the NCEI directory listing, keep the newest details file per year, download it into
``data/raw/storm_events/`` (existing files are skipped; failures are logged and skipped), keep
the configured state's rows, and write one Parquet table (``storm_events`` contract).

Time handling: BEGIN/END_DATE_TIME are local clock times, and CZ_TIMEZONE gives the zone as a
fixed offset such as ``EST-5`` or ``CST-6`` (sign as written: -5 means UTC-5). Each row is
converted with its own offset, so the stored timestamps are tz-aware UTC. An unparseable zone
falls back to UTC-5 (Michigan's usual zone).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from outage import contracts
from outage.config import Config
from outage.net import download_file, make_session, request_with_retry

log = logging.getLogger(__name__)

DETAILS_RE = re.compile(r"StormEvents_details-ftp_v1\.0_d(\d{4})_c(\d{8})\.csv\.gz")
TIME_FORMAT = "%d-%b-%y %H:%M:%S"  # e.g. "26-JUL-23 13:50:00"
ZONE_RE = re.compile(r"^\s*[A-Za-z]+\s*([+-]\d{1,2})\s*$")  # "EST-5" -> -5
DEFAULT_UTC_OFFSET_H = -5
MI_STATE_FIPS = "26"  # county_fips = state FIPS + 3-digit county code (CZ_TYPE "C" only)
DAMAGE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?|\.\d+)\s*([KMB]?)\s*$", re.IGNORECASE)
DAMAGE_MULTIPLIER = {"": 1.0, "K": 1e3, "M": 1e6, "B": 1e9}
DEFAULT_KEEP = (
    "BEGIN_DATE_TIME",
    "END_DATE_TIME",
    "CZ_TYPE",
    "CZ_FIPS",
    "CZ_NAME",
    "EVENT_TYPE",
    "MAGNITUDE",
    "MAGNITUDE_TYPE",
    "DAMAGE_PROPERTY",
    "CZ_TIMEZONE",
)


def newest_files(listing_html: str, years: Iterable[int] | None = None) -> dict[int, str]:
    """Map each year to the details file name with the newest creation date (``_cYYYYMMDD``)."""
    wanted = None if years is None else {int(y) for y in years}
    best: dict[int, tuple[str, str]] = {}
    for match in DETAILS_RE.finditer(listing_html):
        year, created = int(match.group(1)), match.group(2)
        if wanted is not None and year not in wanted:
            continue
        if year not in best or created > best[year][0]:
            best[year] = (created, match.group(0))
    return {year: name for year, (_, name) in sorted(best.items())}


def utc_offset_hours(cz_timezone: Any) -> int:
    """Whole-hour UTC offset from a NOAA zone code such as ``EST-5``; default UTC-5."""
    if isinstance(cz_timezone, str):
        match = ZONE_RE.match(cz_timezone)
        if match:
            return int(match.group(1))
    return DEFAULT_UTC_OFFSET_H


def parse_damage(value: Any) -> float:
    """Dollars from NOAA damage text: ``"10.00K"`` -> 10000, ``"1.5M"`` -> 1.5e6, blank -> NaN."""
    if isinstance(value, str):
        match = DAMAGE_RE.match(value)
        if match:
            return float(match.group(1)) * DAMAGE_MULTIPLIER[match.group(2).upper()]
    return float("nan")


def parse_details(
    path: Path, state: str, keep_columns: Sequence[str] = DEFAULT_KEEP
) -> pd.DataFrame:
    """Read one gzipped details CSV and return rows for ``state`` in the storm_events contract."""
    columns = list(dict.fromkeys([*keep_columns, "STATE"]))
    raw = pd.read_csv(
        path,
        dtype=str,
        low_memory=False,
        usecols=columns,
        compression="gzip",
        encoding="utf-8",
        encoding_errors="replace",
    )
    raw = raw[raw["STATE"].str.strip().str.upper().eq(state.strip().upper())]

    offset = pd.to_timedelta(raw["CZ_TIMEZONE"].map(utc_offset_hours), unit="h")
    begin_local = pd.to_datetime(raw["BEGIN_DATE_TIME"], format=TIME_FORMAT, errors="coerce")
    end_local = pd.to_datetime(raw["END_DATE_TIME"], format=TIME_FORMAT, errors="coerce")
    begin_ts = (begin_local - offset).dt.tz_localize("UTC")
    end_ts = (end_local - offset).dt.tz_localize("UTC").fillna(begin_ts)
    cz_fips = pd.to_numeric(raw["CZ_FIPS"], errors="coerce")

    valid = begin_ts.notna() & cz_fips.notna()
    log.info("storm_events %s: kept %d of %d %s rows", path.name, int(valid.sum()), len(raw), state)
    raw, begin_ts, end_ts, cz_fips = raw[valid], begin_ts[valid], end_ts[valid], cz_fips[valid]

    cz_type = raw["CZ_TYPE"].str.strip()
    county_code = cz_fips.astype("int64").astype(str).str.zfill(3)
    out = pd.DataFrame(
        {
            "begin_ts": begin_ts,
            "end_ts": end_ts,
            "cz_type": cz_type,
            "cz_fips": cz_fips.astype("int64"),
            "county_fips": (MI_STATE_FIPS + county_code).where(cz_type.eq("C")),
            "cz_name": raw["CZ_NAME"].str.strip(),
            "event_type": raw["EVENT_TYPE"].str.strip(),
            "magnitude": pd.to_numeric(raw["MAGNITUDE"], errors="coerce").astype("float64"),
            "magnitude_type": raw["MAGNITUDE_TYPE"].str.strip(),
            "damage_property": raw["DAMAGE_PROPERTY"].map(parse_damage).astype("float64"),
        }
    )
    return out.reset_index(drop=True)


def run(cfg: Config, years: Iterable[int] | None = None) -> dict[str, Any]:
    """Download, parse and write ``processed/storm_events.parquet``. Returns row counts per year."""
    base = str(cfg.get("storm_events.base_url")).rstrip("/") + "/"
    state = str(cfg.get("storm_events.state"))
    keep = tuple(cfg.get("storm_events.keep_columns"))
    wanted = sorted(int(y) for y in (years or cfg.get("storm_events.years")))
    retry = {
        "max_attempts": int(cfg.get("network.max_attempts", 6)),
        "backoff_base": float(cfg.get("network.backoff_base_s", 2.0)),
    }
    raw_dir = cfg.raw / "storm_events"
    failure_log = cfg.logs_dir / "failed_downloads.tsv"
    counts: dict[int, int] = {}
    frames: list[pd.DataFrame] = []

    with make_session() as session:
        listing = request_with_retry(session, base, **retry)
        picked = newest_files(listing.text, wanted)
        absent = sorted(set(wanted) - set(picked))
        if absent:
            log.warning("no Storm Events details file listed for years %s", absent)
        for year, name in picked.items():
            dest = raw_dir / name
            result = download_file(
                base + name, dest, session=session, failure_log=failure_log, **retry
            )
            if not result.ok:
                log.error("storm_events %d skipped after failed download: %s", year, result.error)
                continue
            frame = parse_details(dest, state, keep)
            counts[year] = len(frame)
            frames.append(frame)

    if not frames:
        log.error("no Storm Events rows were read; processed table not written")
        return {"rows": 0, "years": {}}
    table = pd.concat(frames, ignore_index=True)
    contracts.write_table(table, cfg.processed / "storm_events.parquet", "storm_events")
    return {"rows": len(table), "years": counts}
