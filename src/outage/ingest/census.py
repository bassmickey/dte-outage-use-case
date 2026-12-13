"""Census ingest: Michigan county shapes plus county and tract population centers.

Downloads the TIGER/Line county shapefile zip and the Census 2020 center-of-population files,
then writes:

* ``processed/county_shapes.geojson`` (county_fips, county, geometry; WGS84, simplified)
* ``processed/counties.parquet`` (contract ``counties``)
* ``processed/tracts.parquet`` (contract ``tracts``)

Every FIPS code is a zero-padded 5-character string (2-digit state + 3-digit county, or
11-character tract GEOID). Existing outputs are kept, so a rerun only re-downloads what is
missing.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import pandas as pd

from outage.config import Config
from outage.contracts import write_table
from outage.net import download_file

log = logging.getLogger(__name__)

WGS84 = "EPSG:4326"
SQ_METERS_PER_SQ_MILE = 2_589_988.11
MICHIGAN_COUNTY_COUNT = 83


def run(cfg: Config) -> dict[str, int]:
    """Download the census inputs and build the county and tract tables. Returns row counts."""
    raw_dir = cfg.raw / "census"
    failure_log = cfg.logs_dir / "failed_downloads.tsv"
    state = str(cfg.get("census.state_fips")).zfill(2)

    shapes_zip = _download_first(cfg.get("census.county_shapes_urls"), raw_dir, failure_log)
    county_csv = _download_first([cfg.get("census.county_centers_url")], raw_dir, failure_log)
    tract_csv = _download_first([cfg.get("census.tract_centers_url")], raw_dir, failure_log)

    cfg.processed.mkdir(parents=True, exist_ok=True)
    counties_out = cfg.processed / "counties.parquet"
    tracts_out = cfg.processed / "tracts.parquet"
    shapes_out = cfg.processed / "county_shapes.geojson"

    if counties_out.exists() and shapes_out.exists():
        log.info("counties already built: %s", counties_out)
        n_counties = len(pd.read_parquet(counties_out))
    else:
        tolerance = float(cfg.get("census.simplify_tolerance_deg"))
        shapes = read_county_shapes(shapes_zip, state, tolerance)
        shapes[["county_fips", "county", "geometry"]].to_file(str(shapes_out), driver="GeoJSON")
        counties = build_counties(shapes, parse_county_centers(county_csv, state))
        write_table(counties, counties_out, "counties")
        n_counties = len(counties)
    _check_county_count(n_counties)

    if tracts_out.exists():
        log.info("tracts already built: %s", tracts_out)
        n_tracts = len(pd.read_parquet(tracts_out))
    else:
        tracts = parse_tract_centers(tract_csv, state)
        write_table(tracts, tracts_out, "tracts")
        n_tracts = len(tracts)

    log.info("census: %d counties, %d tracts", n_counties, n_tracts)
    return {"counties": n_counties, "tracts": n_tracts}


def _download_first(urls: Sequence[str], dest_dir: Path, failure_log: Path) -> Path:
    """Download the first URL that succeeds into ``dest_dir``; raise if none does."""
    for url in urls:
        result = download_file(url, dest_dir / Path(url).name, failure_log=failure_log)
        if result.ok:
            return result.path
        log.warning("census download failed, trying next source: %s", url)
    raise RuntimeError(f"census download failed for every source: {', '.join(urls)}")


def read_county_shapes(zip_path: Path, state_fips: str, tolerance: float) -> gpd.GeoDataFrame:
    """Read the county shapefile zip, keep one state, reproject to WGS84 and simplify.

    ``land_area_sqmi`` comes from ALAND (square meters).
    """
    raw = gpd.read_file(zip_path)
    state_rows = raw[raw["STATEFP"].astype(str).str.zfill(2) == state_fips]
    state_rows = state_rows.to_crs(WGS84).reset_index(drop=True)
    return gpd.GeoDataFrame(
        {
            "county_fips": _pad(state_rows["STATEFP"], 2) + _pad(state_rows["COUNTYFP"], 3),
            "county": state_rows["NAME"].astype(str),
            "land_area_sqmi": state_rows["ALAND"].astype(float) / SQ_METERS_PER_SQ_MILE,
        },
        geometry=state_rows.geometry.simplify(tolerance, preserve_topology=True),
    )


def parse_county_centers(path: Path, state_fips: str) -> pd.DataFrame:
    """Parse the Census county center-of-population file for one state.

    Returns county_fips, pop_lat, pop_lon, population.
    """
    df = _state_rows(_read_census_csv(path), state_fips)
    return pd.DataFrame(
        {
            "county_fips": _pad(df["STATEFP"], 2) + _pad(df["COUNTYFP"], 3),
            "pop_lat": df["LATITUDE"].astype(float),
            "pop_lon": df["LONGITUDE"].astype(float),
            "population": pd.to_numeric(df["POPULATION"]),
        }
    )


def parse_tract_centers(path: Path, state_fips: str) -> pd.DataFrame:
    """Parse the Census tract center-of-population file for one state.

    Returns tract_geoid, county_fips, population, lat, lon (contract ``tracts``).
    """
    df = _state_rows(_read_census_csv(path), state_fips)
    county_fips = _pad(df["STATEFP"], 2) + _pad(df["COUNTYFP"], 3)
    return pd.DataFrame(
        {
            "tract_geoid": county_fips + _pad(df["TRACTCE"], 6),
            "county_fips": county_fips,
            "population": pd.to_numeric(df["POPULATION"]),
            "lat": df["LATITUDE"].astype(float),
            "lon": df["LONGITUDE"].astype(float),
        }
    )


def build_counties(shapes: gpd.GeoDataFrame, centers: pd.DataFrame) -> pd.DataFrame:
    """Join county shapes to population centers on county_fips (geometry is dropped).

    Counties without a center are dropped by the inner join.
    """
    attributes = pd.DataFrame(shapes.drop(columns=shapes.geometry.name))
    return attributes.merge(centers, on="county_fips", how="inner")[
        [
            "county_fips",
            "county",
            "land_area_sqmi",
            "pop_lat",
            "pop_lon",
            "population",
        ]
    ]


def _check_county_count(n: int) -> None:
    if n != MICHIGAN_COUNTY_COUNT:
        log.warning("expected %d Michigan counties, found %d", MICHIGAN_COUNTY_COUNT, n)


def _read_census_csv(path: Path) -> pd.DataFrame:
    """Read a Census CSV as strings; tolerate a UTF-8 BOM or a latin-1 encoded file."""
    try:
        df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(path, dtype=str, encoding="latin-1")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _state_rows(df: pd.DataFrame, state_fips: str) -> pd.DataFrame:
    padded = df.assign(STATEFP=_pad(df["STATEFP"], 2))
    return padded[padded["STATEFP"] == state_fips.zfill(2)].reset_index(drop=True)


def _pad(series: pd.Series, width: int) -> pd.Series:
    return series.astype(str).str.strip().str.zfill(width)
