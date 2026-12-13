"""Offline tests for the census ingest: parsers, shapefile reader, joins and HTTP fallback."""

from __future__ import annotations

import io
import logging
import zipfile
from pathlib import Path

import geopandas as gpd
import pytest
import responses
from shapely.geometry import box

from outage.config import Config
from outage.contracts import read_table
from outage.ingest import census

pytestmark = pytest.mark.unit

SHAPES_URL_1 = "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_county_500k.zip"
SHAPES_URL_2 = "https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_county_500k.zip"
COUNTY_URL = "https://www2.census.gov/geo/docs/reference/cenpop2020/county/CenPop2020_Mean_CO.txt"
TRACT_URL = "https://www2.census.gov/geo/docs/reference/cenpop2020/tract/CenPop2020_Mean_TR26.txt"

COUNTY_CENTERS = (
    "﻿STATEFP,COUNTYFP,COUNAME,STNAME,POPULATION,LATITUDE,LONGITUDE\n"
    "26,001,Alcona,Michigan,10000,+44.6,-83.4\n"
    "26,002,Alger,Michigan,9000,+46.4,-86.6\n"
    "26,003,Allegan,Michigan,120000,+42.6,-85.8\n"
    "27,001,Aitkin,Minnesota,16000,+46.5,-93.6\n"
)
TRACT_CENTERS = (
    "﻿STATEFP,COUNTYFP,TRACTCE,POPULATION,LATITUDE,LONGITUDE\n"
    "26,001,000100,4000,+44.7,-83.3\n"
    "26,003,000201,2500,+42.5,-85.9\n"
    "27,001,000100,1000,+46.5,-93.6\n"
)


def _shapes_zip_bytes(tmp_path: Path) -> bytes:
    """Three Michigan county squares plus one non-Michigan row, zipped as a shapefile."""
    # Arrange
    gdf = gpd.GeoDataFrame(
        {
            "STATEFP": ["26", "26", "26", "27"],
            "COUNTYFP": ["001", "002", "003", "001"],
            "NAME": ["Alcona", "Alger", "Allegan", "Aitkin"],
            "ALAND": [2_589_988.11, 2 * 2_589_988.11, 4 * 2_589_988.11, 1000.0],
            "geometry": [box(0, 0, 1, 1), box(1, 0, 2, 1), box(2, 0, 3, 1), box(5, 5, 6, 6)],
        },
        crs="EPSG:4269",
    )
    src = tmp_path / "src"
    src.mkdir()
    gdf.to_file(src / "counties.shp")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for part in src.glob("counties.*"):
            zf.write(part, arcname=part.name)
    return buf.getvalue()


def _register_inputs(zip_bytes: bytes, first_shapes_status: int = 200) -> None:
    responses.add(responses.GET, SHAPES_URL_1, body=zip_bytes, status=first_shapes_status)
    responses.add(responses.GET, SHAPES_URL_2, body=zip_bytes, status=200)
    responses.add(responses.GET, COUNTY_URL, body=COUNTY_CENTERS.encode("utf-8"), status=200)
    responses.add(responses.GET, TRACT_URL, body=TRACT_CENTERS.encode("utf-8"), status=200)


def test_parse_county_centers_filters_state_and_handles_bom(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "county.txt"
    path.write_text(COUNTY_CENTERS, encoding="utf-8")

    # Act
    df = census.parse_county_centers(path, "26")

    # Assert
    assert list(df["county_fips"]) == ["26001", "26002", "26003"]
    assert df["pop_lat"].dtype == float
    assert df.loc[0, "pop_lat"] == pytest.approx(44.6)
    assert list(df["population"]) == [10000, 9000, 120000]


def test_parse_county_centers_falls_back_to_latin1(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "county_latin1.txt"
    path.write_bytes(
        "STATEFP,COUNTYFP,COUNAME,STNAME,POPULATION,LATITUDE,LONGITUDE\n"
        "26,001,Do\xf1a,Michigan,10,+44.0,-83.0\n".encode("latin-1")
    )

    # Act
    df = census.parse_county_centers(path, "26")

    # Assert
    assert list(df["county_fips"]) == ["26001"]
    assert df.loc[0, "pop_lon"] == pytest.approx(-83.0)


def test_parse_tract_centers_builds_geoid(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "tract.txt"
    path.write_text(TRACT_CENTERS, encoding="utf-8")

    # Act
    df = census.parse_tract_centers(path, "26")

    # Assert
    assert list(df["tract_geoid"]) == ["26001000100", "26003000201"]
    assert list(df["county_fips"]) == ["26001", "26003"]
    assert list(df.columns) == ["tract_geoid", "county_fips", "population", "lat", "lon"]


def test_read_county_shapes_keeps_state_and_converts_area(tmp_path: Path) -> None:
    # Arrange
    zip_path = tmp_path / "shapes.zip"
    zip_path.write_bytes(_shapes_zip_bytes(tmp_path))

    # Act
    shapes = census.read_county_shapes(zip_path, "26", tolerance=0.005)

    # Assert
    assert list(shapes["county_fips"]) == ["26001", "26002", "26003"]
    assert list(shapes["county"]) == ["Alcona", "Alger", "Allegan"]
    assert list(shapes["land_area_sqmi"]) == pytest.approx([1.0, 2.0, 4.0])
    assert shapes.crs.to_string() == "EPSG:4326"


def test_build_counties_inner_joins_and_drops_geometry(tmp_path: Path) -> None:
    # Arrange
    zip_path = tmp_path / "shapes.zip"
    zip_path.write_bytes(_shapes_zip_bytes(tmp_path))
    shapes = census.read_county_shapes(zip_path, "26", tolerance=0.005)
    centers_path = tmp_path / "county.txt"
    centers_path.write_text(COUNTY_CENTERS, encoding="utf-8")
    centers = census.parse_county_centers(centers_path, "26").iloc[:2]

    # Act
    counties = census.build_counties(shapes, centers)

    # Assert
    assert list(counties["county_fips"]) == ["26001", "26002"]
    assert "geometry" not in counties.columns
    assert list(counties.columns) == [
        "county_fips",
        "county",
        "land_area_sqmi",
        "pop_lat",
        "pop_lon",
        "population",
    ]


def test_check_county_count_warns_only_when_unexpected(caplog: pytest.LogCaptureFixture) -> None:
    # Arrange
    caplog.set_level(logging.WARNING, logger="outage.ingest.census")

    # Act
    census._check_county_count(83)
    quiet = list(caplog.records)
    census._check_county_count(82)

    # Assert
    assert quiet == []
    assert any("expected 83" in rec.getMessage() for rec in caplog.records)


@responses.activate
def test_run_builds_all_outputs(cfg: Config, tmp_path: Path) -> None:
    # Arrange
    _register_inputs(_shapes_zip_bytes(tmp_path))

    # Act
    result = census.run(cfg)

    # Assert
    assert result == {"counties": 3, "tracts": 2}
    counties = read_table(cfg.processed / "counties.parquet", "counties")
    assert list(counties["county_fips"]) == ["26001", "26002", "26003"]
    tracts = read_table(cfg.processed / "tracts.parquet", "tracts")
    assert list(tracts["tract_geoid"]) == ["26001000100", "26003000201"]
    geojson = gpd.read_file(cfg.processed / "county_shapes.geojson")
    assert list(geojson.columns) == ["county_fips", "county", "geometry"]
    assert len(geojson) == 3


@responses.activate
def test_run_falls_back_to_second_shapes_url(cfg: Config, tmp_path: Path) -> None:
    # Arrange
    _register_inputs(_shapes_zip_bytes(tmp_path), first_shapes_status=404)

    # Act
    result = census.run(cfg)

    # Assert
    assert result["counties"] == 3
    urls_called = [call.request.url for call in responses.calls]
    assert SHAPES_URL_1 in urls_called and SHAPES_URL_2 in urls_called
    failure_log = (cfg.logs_dir / "failed_downloads.tsv").read_text(encoding="utf-8")
    assert SHAPES_URL_1 in failure_log


@responses.activate
def test_run_raises_when_every_shapes_url_fails(cfg: Config) -> None:
    # Arrange
    responses.add(responses.GET, SHAPES_URL_1, status=404)
    responses.add(responses.GET, SHAPES_URL_2, status=404)

    # Act
    with pytest.raises(RuntimeError, match="every source"):
        census.run(cfg)

    # Assert
    assert not (cfg.processed / "counties.parquet").exists()


@responses.activate
def test_run_rerun_skips_existing_outputs(cfg: Config, tmp_path: Path) -> None:
    # Arrange
    _register_inputs(_shapes_zip_bytes(tmp_path))
    first = census.run(cfg)
    calls_after_first = len(responses.calls)
    counties_mtime = (cfg.processed / "counties.parquet").stat().st_mtime_ns

    # Act
    second = census.run(cfg)

    # Assert
    assert second == first
    assert len(responses.calls) == calls_after_first
    assert (cfg.processed / "counties.parquet").stat().st_mtime_ns == counties_mtime


@responses.activate
def test_run_counts_existing_tables_when_only_tracts_missing(cfg: Config, tmp_path: Path) -> None:
    # Arrange
    _register_inputs(_shapes_zip_bytes(tmp_path))
    census.run(cfg)
    (cfg.processed / "tracts.parquet").unlink()

    # Act
    result = census.run(cfg)

    # Assert
    assert result == {"counties": 3, "tracts": 2}
    assert (cfg.processed / "tracts.parquet").exists()
