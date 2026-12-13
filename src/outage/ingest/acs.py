"""ACS ingest: tract "year structure built" (table B25034) as a proxy for local infrastructure age.

Source: ACS 5-year table B25034, table-based summary file. The Census API now requires a key, so
the pipe-delimited ``.dat`` summary file is used instead (no key). It has one row per geography;
only Michigan census tracts (``GEO_ID`` ``1400000US26...``) are kept, read line by line so the
50 MB file is never loaded whole.

Columns used: E001 total units; E002 built 2020 or later; E003 2010-2019; E004 2000-2009;
E005 1990-1999; E006 1980-1989; E007 1970-1979; E008 1960-1969; E009 1950-1959; E010 1940-1949;
E011 1939 or earlier. Margins (M columns) are not used.

Median assumptions (documented because the table's bins are open-ended):

* "1939 or earlier" is treated as 1920-1939.
* "2020 or later" is treated as 2020-2023 (the 2019-2023 vintage ends in 2023).
* Inside a bin, the median is interpolated linearly (grouped-data median).
* A tract with no units in its bins (units_total 0) gets NaN.

Writes ``processed/tract_year_built.parquet`` (contract ``tract_year_built``). Skipped when the
output exists and is newer than the raw file.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from outage.config import Config
from outage.contracts import read_table, write_table
from outage.net import download_file, make_session

log = logging.getLogger(__name__)

MI_STATE_FIPS = "26"
GEO_PREFIX = "1400000US"  # census tracts in the summary file
TOTAL_ID = "B25034_E001"
# (output column, ACS estimate id, lower year, upper year + 1), newest first as in the table.
BIN_COLUMNS: tuple[tuple[str, str, int, int], ...] = (
    ("built_2020_later", "B25034_E002", 2020, 2024),
    ("built_2010_2019", "B25034_E003", 2010, 2020),
    ("built_2000_2009", "B25034_E004", 2000, 2010),
    ("built_1990_1999", "B25034_E005", 1990, 2000),
    ("built_1980_1989", "B25034_E006", 1980, 1990),
    ("built_1970_1979", "B25034_E007", 1970, 1980),
    ("built_1960_1969", "B25034_E008", 1960, 1970),
    ("built_1950_1959", "B25034_E009", 1950, 1960),
    ("built_1940_1949", "B25034_E010", 1940, 1950),
    ("built_1939_earlier", "B25034_E011", 1920, 1940),
)
# Chronological (oldest first) [lower, upper) edges, used by median_year.
_EDGES_OLDEST_FIRST = tuple((lo, hi) for *_, lo, hi in reversed(BIN_COLUMNS))
ESTIMATE_IDS = (TOTAL_ID, *(est for _, est, _, _ in BIN_COLUMNS))
OUTPUT_NAME = "tract_year_built.parquet"


def median_year(counts: Any) -> float:
    """Grouped-data median year from the 10 bin counts in table order (2020+ first, 1939- last).

    Linear interpolation inside the bin holding the median. Returns NaN when there are no units.
    """
    c = np.asarray(counts, dtype=float)
    if c.shape != (len(BIN_COLUMNS),):
        raise ValueError(f"median_year needs {len(BIN_COLUMNS)} bin counts, got shape {c.shape}")
    c = c[::-1]  # oldest bin first
    total = float(c.sum())
    if total <= 0:
        return float("nan")
    half = total / 2.0
    cum = np.cumsum(c)
    k = int(np.searchsorted(cum, half, side="left"))
    lo, hi = _EDGES_OLDEST_FIRST[k]
    before = float(cum[k] - c[k])
    return float(lo + (half - before) / c[k] * (hi - lo))


def _column_positions(header: list[str], path: Path) -> dict[str, int]:
    needed = ["GEO_ID", *ESTIMATE_IDS]
    missing = [name for name in needed if name not in header]
    if missing:
        raise ValueError(
            f"{path}: not the B25034 summary file (missing {missing[:3]}); "
            "delete the raw file and download again"
        )
    return {name: header.index(name) for name in needed}


def read_michigan_tracts(path: Path) -> pd.DataFrame:
    """Stream the summary file; return the Michigan tract rows (contract ``tract_year_built``)."""
    prefix = GEO_PREFIX + MI_STATE_FIPS
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        header = [name.strip() for name in fh.readline().rstrip("\r\n").split("|")]
        pos = _column_positions(header, path)
        kept = [line.rstrip("\r\n").split("|") for line in fh if line.startswith(prefix)]
    if not kept:
        raise ValueError(f"{path}: no Michigan tract rows found")

    geo_ids = [fields[pos["GEO_ID"]] for fields in kept]
    tracts = [geo[len(GEO_PREFIX) :] for geo in geo_ids]
    counts = np.array(
        [[int(fields[pos[est]]) for est in ESTIMATE_IDS] for fields in kept],
        dtype=np.int64,
    )
    out = pd.DataFrame(
        {
            "tract_geoid": tracts,
            "county_fips": [t[:5] for t in tracts],
            "units_total": counts[:, 0],
        }
    )
    for j, (name, _, _, _) in enumerate(BIN_COLUMNS, start=1):
        out[name] = counts[:, j]
    out["median_year_built"] = [median_year(row) for row in counts[:, 1:]]
    return out


def _summary(table: pd.DataFrame) -> dict[str, int]:
    return {"tracts": len(table), "counties": int(table["county_fips"].nunique())}


def run(cfg: Config) -> dict[str, int]:
    """Download the ACS summary file (once) and write the Michigan tract table. Returns counts."""
    url = str(cfg.get("condition_data.acs.url"))
    raw = cfg.raw / "acs" / Path(url).name
    out = cfg.processed / OUTPUT_NAME
    if out.exists() and raw.exists() and out.stat().st_mtime >= raw.stat().st_mtime:
        log.info("tract_year_built already built: %s", out)
        return _summary(read_table(out, "tract_year_built"))

    failure_log = cfg.logs_dir / "failed_downloads.tsv"
    retry = {
        "max_attempts": int(cfg.get("network.max_attempts", 6)),
        "backoff_base": float(cfg.get("network.backoff_base_s", 2.0)),
    }
    with make_session() as session:
        result = download_file(
            url, raw, session=session, failure_log=failure_log, timeout=600.0, **retry
        )
    if result.status == "failed":
        raise RuntimeError(f"ACS download failed: {url} ({result.error})")

    table = read_michigan_tracts(raw)
    write_table(table, out, "tract_year_built")
    log.info("acs: %d Michigan tracts in %d counties", len(table), table["county_fips"].nunique())
    return _summary(table)
