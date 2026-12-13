"""EAGLE-I county outage ingest (IMPLEMENTATION_PLAN section 4.1).

Downloads the Figshare yearly county outage CSVs one year at a time, keeps the Michigan rows in
``data/interim/eaglei_mi_{year}.parquet`` and writes two processed tables:

* ``county_customers.parquet`` from MCC.csv (modeled customers per Michigan county)
* ``coverage.parquet`` from coverage_history.csv (share of Michigan customers reporting, by year)

Yearly files name the customer column ``customers_out`` (2018-2022, 2024-2025) or ``sum`` (2023),
and the time column ``run_start_time``. Columns are detected by name. Source timestamps are naive;
they are localized with ``eaglei.source_timezone`` (UTC by default) and stored as UTC.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow.parquet as pq
import requests

from outage.config import Config, parse_years
from outage.contracts import write_table
from outage.net import DownloadError, download_file, make_session, request_with_retry

log = logging.getLogger(__name__)

DEFAULT_USER_AGENT = "outage-outlook/0.1 (research demo)"
MI_STATE_FIPS = "26"
# coverage_history.csv keys states by postal code; the default argument is the full name.
COVERAGE_STATE_CODES = {"michigan": "MI"}
CUSTOMER_COLUMNS = ("customers_out", "sum")
TIME_COLUMNS = ("run_start_time", "timestamp", "time")
OUTPUT_COLUMNS = ["fips_code", "county", "state", "customers_out", "ts"]


def detect_columns(names: Iterable[str]) -> dict[str, str]:
    """Map canonical column names to the file's own names, matching case-insensitively.

    Returns ``{"fips_code", "county", "state", "customers_out", "ts"}`` mapped to actual column
    names. Raises ValueError when a required column is missing.
    """
    lookup = {str(name).strip().lower(): str(name) for name in names}
    wanted: dict[str, tuple[str, ...]] = {
        "fips_code": ("fips_code",),
        "county": ("county",),
        "state": ("state",),
        "customers_out": CUSTOMER_COLUMNS,
        "ts": TIME_COLUMNS,
    }
    found: dict[str, str] = {}
    for canonical, candidates in wanted.items():
        hit = next((lookup[c] for c in candidates if c in lookup), None)
        if hit is None:
            raise ValueError(f"EAGLE-I file has no {canonical!r} column; found {sorted(lookup)}")
        found[canonical] = hit
    return found


def _quote(column: str) -> str:
    return '"' + column.replace('"', '""') + '"'


def _header(csv_path: Path) -> list[str]:
    return list(pd.read_csv(csv_path, nrows=0, encoding="utf-8-sig", dtype=str).columns)


def extract_michigan(csv_path: Path, states: list[str], source_tz: str) -> pd.DataFrame:
    """Read one yearly EAGLE-I CSV with DuckDB and keep the rows whose state is in ``states``.

    Output columns: ``fips_code`` (5-character str), ``county``, ``state``, ``customers_out``
    (float) and ``ts`` (UTC). Rows with a missing customer count or timestamp are dropped,
    because the contract does not allow nulls there.
    """
    cols = detect_columns(_header(Path(csv_path)))
    placeholders = ", ".join("?" for _ in states)
    query = f"""
        SELECT lpad(CAST({_quote(cols["fips_code"])} AS VARCHAR), 5, '0') AS fips_code,
               TRIM(CAST({_quote(cols["county"])} AS VARCHAR)) AS county,
               TRIM(CAST({_quote(cols["state"])} AS VARCHAR)) AS state,
               TRY_CAST({_quote(cols["customers_out"])} AS DOUBLE) AS customers_out,
               TRY_CAST({_quote(cols["ts"])} AS TIMESTAMP) AS ts_local
        FROM read_csv(?, header = true, all_varchar = true)
        WHERE TRIM({_quote(cols["state"])}) IN ({placeholders})
    """
    # The connection closes when the block exits, so the CSV is no longer open for deletion.
    with duckdb.connect() as con:
        df = con.execute(query, [str(csv_path), *states]).fetchdf()

    before = len(df)
    df = df.dropna(subset=["customers_out", "ts_local"])
    log.info("%s: dropped %d rows with missing customers or time", csv_path.name, before - len(df))
    df["ts"] = pd.to_datetime(df.pop("ts_local")).dt.tz_localize(source_tz).dt.tz_convert("UTC")
    return df[OUTPUT_COLUMNS].reset_index(drop=True)


def parse_mcc(path: Path, state_fips: str = MI_STATE_FIPS) -> pd.DataFrame:
    """Read MCC.csv (modeled customers per county) into ``county_fips`` and ``customers``.

    The file has a UTF-8 BOM, unpadded FIPS codes and a trailing "Grand Total" row. Non-numeric
    rows are dropped, FIPS are zero-padded to 5 characters, and only counties whose FIPS starts
    with ``state_fips`` are kept (pass ``""`` for every county).
    """
    raw = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    lookup = {str(c).strip().lower(): c for c in raw.columns}
    if "county_fips" not in lookup or "customers" not in lookup:
        raise ValueError(f"MCC file needs County_FIPS and Customers columns; found {list(raw)}")
    fips = raw[lookup["county_fips"]].str.strip()
    numeric = fips.str.fullmatch(r"\d{1,5}", na=False)
    customers = pd.to_numeric(
        raw[lookup["customers"]].str.strip().str.replace(",", "", regex=False), errors="coerce"
    )
    out = pd.DataFrame(
        {
            "county_fips": fips[numeric].str.zfill(5),
            "customers": customers[numeric],
        }
    )
    out = out[out["county_fips"].str.startswith(state_fips)]
    return out.dropna(subset=["customers"]).reset_index(drop=True)


def parse_coverage(path: Path, state: str = "Michigan") -> pd.DataFrame:
    """Yearly share of customers reporting for one state, from coverage_history.csv.

    The file dates each row like ``1/1/18`` and names states by postal code. The yearly value is
    ``min_pct_covered`` (the worst month in the year, the conservative choice). Values above 1
    are treated as percentages and divided by 100. Output: ``year`` (int) and ``coverage`` (0-1).
    """
    raw = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    code = COVERAGE_STATE_CODES.get(state.lower(), state)
    rows = raw[raw["state"].str.strip() == code]
    year = pd.to_datetime(rows["year"].str.strip(), format="%m/%d/%y").dt.year.astype("int64")
    pct = pd.to_numeric(rows["min_pct_covered"], errors="coerce")
    if pct.max() > 1:
        pct = pct / 100.0
    out = pd.DataFrame({"year": year, "coverage": pct.astype("float64")}).dropna()
    return out.groupby("year", as_index=False)["coverage"].min()


def _config_table(cfg: Config) -> dict[str, tuple[str, int | None]]:
    template = str(cfg.get("eaglei.download_url_template"))
    entries = [*cfg.get("eaglei.files").values(), *cfg.get("eaglei.aux_files").values()]
    return {e["name"]: (template.format(id=e["id"]), None) for e in entries}


def _net_kwargs(cfg: Config) -> dict[str, Any]:
    return {
        "max_attempts": int(cfg.get("network.max_attempts", 6)),
        "backoff_base": float(cfg.get("network.backoff_base_s", 2.0)),
        "timeout": float(cfg.get("network.timeout_s", 60)),
    }


def _figshare_files(cfg: Config, session: requests.Session) -> dict[str, tuple[str, int | None]]:
    url = str(cfg.get("eaglei.figshare_api"))
    try:
        resp = request_with_retry(session, url, **_net_kwargs(cfg))
        files = resp.json()["files"]
        return {f["name"]: (f["download_url"], f.get("size")) for f in files}
    except (DownloadError, requests.RequestException, ValueError, KeyError, TypeError) as exc:
        log.warning("Figshare API unavailable (%s); using the config file table", exc)
        return {}


def file_table(cfg: Config, session: requests.Session) -> dict[str, tuple[str, int | None]]:
    """Map every yearly and aux file name to ``(download_url, size)``.

    The Figshare API is preferred. Names the API does not list, or every name when the API fails,
    fall back to the ids in the config. Size is None for config entries.
    """
    api = _figshare_files(cfg, session)
    table: dict[str, tuple[str, int | None]] = {}
    for name, fallback in _config_table(cfg).items():
        if name in api:
            table[name] = api[name]
        else:
            log.warning("%s not listed by Figshare; using the config URL", name)
            table[name] = fallback
    return table


def _fetch(
    name: str,
    table: dict[str, tuple[str, int | None]],
    session: requests.Session,
    raw_dir: Path,
    failure_log: Path,
    net: dict[str, Any],
) -> Path | None:
    entry = table.get(name)
    if entry is None:
        log.error("EAGLE-I aux file %s is not in the file table", name)
        return None
    url, size = entry
    result = download_file(
        url,
        raw_dir / name,
        session=session,
        expected_size=size,
        failure_log=failure_log,
        **net,
    )
    return result.path if result.ok else None


def _publish_aux(
    cfg: Config,
    table: dict[str, tuple[str, int | None]],
    session: requests.Session,
    raw_dir: Path,
    failure_log: Path,
    net: dict[str, Any],
) -> None:
    aux = cfg.get("eaglei.aux_files")
    mcc = _fetch(aux["mcc"]["name"], table, session, raw_dir, failure_log, net)
    if mcc is not None:
        frame = parse_mcc(mcc)
        write_table(frame, cfg.processed / "county_customers.parquet", "county_customers")
    coverage = _fetch(aux["coverage"]["name"], table, session, raw_dir, failure_log, net)
    if coverage is not None:
        frame = parse_coverage(coverage)
        write_table(frame, cfg.processed / "coverage.parquet", "coverage")
    # DQI is kept in raw/ for reference; nothing in this step parses it.
    _fetch(aux["dqi"]["name"], table, session, raw_dir, failure_log, net)


def _resolve_years(cfg: Config, years: list[int] | str | None) -> list[int]:
    if years is None:
        return sorted(int(y) for y in cfg.get("years.eaglei"))
    if isinstance(years, str):
        return parse_years(years)
    return sorted(int(y) for y in years)


def _parquet_rows(path: Path) -> int:
    return int(pq.ParquetFile(path).metadata.num_rows)


def run(
    cfg: Config, years: list[int] | str | None = None, delete_raw: bool = False
) -> dict[str, Any]:
    """Download, extract and publish EAGLE-I data for Michigan. Idempotent and resumable.

    Years are processed one at a time. A year whose interim parquet exists is skipped. A failed
    download is logged and reported under ``failed``; the next year still runs.
    """
    year_list = _resolve_years(cfg, years)
    states = [str(s) for s in cfg.get("eaglei.states")]
    source_tz = str(cfg.get("eaglei.source_timezone", "UTC"))
    raw_dir = cfg.raw / "eaglei"
    raw_dir.mkdir(parents=True, exist_ok=True)
    failure_log = cfg.logs_dir / "failed_downloads.tsv"
    net = _net_kwargs(cfg)
    log.info("EAGLE-I timestamps assumed to be %s and stored as UTC", source_tz)

    session = make_session(str(cfg.get("network.user_agent", DEFAULT_USER_AGENT)))
    rows_by_year: dict[int, int] = {}
    failed: list[int] = []
    try:
        table = file_table(cfg, session)
        _publish_aux(cfg, table, session, raw_dir, failure_log, net)
        for year in year_list:
            out_path = cfg.interim / f"eaglei_mi_{year}.parquet"
            if out_path.exists():
                rows_by_year[year] = _parquet_rows(out_path)
                log.info("EAGLE-I %s already extracted (%s); skipping", year, out_path.name)
                continue
            name = f"eaglei_outages_{year}.csv"
            entry = table.get(name)
            if entry is None:
                log.error(
                    "EAGLE-I %s: no file named %s in the Figshare record or config", year, name
                )
                failed.append(year)
                continue
            url, size = entry
            free_gb = shutil.disk_usage(cfg.raw).free / 1e9
            log.info("EAGLE-I %s: %.1f GB free before download", year, free_gb)
            csv_path = raw_dir / name
            result = download_file(
                url,
                csv_path,
                session=session,
                expected_size=size,
                progress=True,
                failure_log=failure_log,
                **net,
            )
            if not result.ok:
                failed.append(year)
                continue
            frame = extract_michigan(csv_path, states, source_tz)
            write_table(frame, out_path, "eaglei_mi")
            rows_by_year[year] = len(frame)
            log.info("EAGLE-I %s: wrote %d Michigan rows to %s", year, len(frame), out_path.name)
            if delete_raw:
                csv_path.unlink()
    finally:
        session.close()
    return {"years": rows_by_year, "failed": failed}
