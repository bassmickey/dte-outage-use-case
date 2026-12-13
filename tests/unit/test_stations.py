"""Offline tests for the weather station list and county-to-station matching."""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
import responses
from shapely.geometry import box

from outage import contracts
from outage.config import Config
from outage.ingest import stations as st

pytestmark = pytest.mark.unit

NETWORKS = ("MI_ASOS", "OH_ASOS", "IN_ASOS", "WI_ASOS")


def _geo_url(cfg: Config, network: str) -> str:
    return cfg.get("stations.geojson_url_template").format(network=network)


def _csv_url(cfg: Config, network: str) -> str:
    return cfg.get("stations.csv_url_template").format(network=network)


def _write_county_inputs(cfg: Config) -> None:
    """Tiny counties.parquet and county_shapes.geojson: a Michigan box split into two counties."""
    cfg.processed.mkdir(parents=True, exist_ok=True)
    counties = pd.DataFrame(
        {
            "county_fips": ["26163", "26161"],
            "county": ["Wayne", "Washtenaw"],
            "land_area_sqmi": [614.0, 710.0],
            "pop_lat": [42.30, 42.30],
            "pop_lon": [-83.20, -85.20],
            "population": [1_750_000.0, 370_000.0],
        }
    )
    contracts.write_table(counties, cfg.processed / "counties.parquet", "counties")
    shapes = gpd.GeoDataFrame(
        {"county_fips": ["26161", "26163"], "county": ["Washtenaw", "Wayne"]},
        geometry=[box(-86.0, 42.0, -84.0, 44.0), box(-84.0, 42.0, -83.0, 44.0)],
        crs="EPSG:4326",
    )
    shapes.to_file(cfg.processed / "county_shapes.geojson", driver="GeoJSON")


def _register_geojson(cfg: Config, fixtures_dir: Path, networks=NETWORKS) -> None:
    for network in networks:
        body = (fixtures_dir / "stations" / f"{network}.geojson").read_text(encoding="utf-8")
        responses.add(
            responses.GET,
            _geo_url(cfg, network),
            body=body,
            status=200,
            content_type="application/json",
        )


def _stations_at(points: list[tuple[str, float, float]]) -> pd.DataFrame:
    """Station table from (id, lat, lon) tuples, shaped like the ``stations`` contract."""
    return pd.DataFrame(
        {
            "station": [p[0] for p in points],
            "icao": [st.icao_for(p[0]) for p in points],
            "name": [p[0] for p in points],
            "lat": [p[1] for p in points],
            "lon": [p[2] for p in points],
            "network": ["MI_ASOS"] * len(points),
        }
    )


def _county_at(lat: float, lon: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "county_fips": ["26163"],
            "county": ["Wayne"],
            "land_area_sqmi": [614.0],
            "pop_lat": [lat],
            "pop_lon": [lon],
            "population": [1_000.0],
        }
    )


@pytest.mark.parametrize(
    ("asos_id", "icao"),
    [("DTW", "KDTW"), ("dtw", "KDTW"), ("KDTW", "KDTW"), ("CYXX", "CYXX")],
)
def test_icao_for_adds_k_to_three_letter_ids(asos_id: str, icao: str) -> None:
    # Arrange
    # (parameters supplied by pytest)

    # Act
    result = st.icao_for(asos_id)

    # Assert
    assert result == icao


@pytest.mark.parametrize(
    ("icao", "asos_id"),
    [("KDTW", "DTW"), ("DTW", "DTW"), ("CYXX", "CYXX")],
)
def test_station_for_strips_k_from_four_letter_ids(icao: str, asos_id: str) -> None:
    # Arrange
    # (parameters supplied by pytest)

    # Act
    result = st.station_for(icao)

    # Assert
    assert result == asos_id


def test_match_counties_picks_nearest_three_within_radius() -> None:
    # Arrange
    # 0.1, 0.2, 0.3 and 0.5 degrees north of the center: ~11, 22, 33 and 56 km.
    # 1.5 degrees north (~167 km) is outside the 75 km radius.
    stations = _stations_at(
        [
            ("S1", 42.1, -83.0),
            ("S2", 42.2, -83.0),
            ("S3", 42.3, -83.0),
            ("S4", 42.5, -83.0),
            ("FAR", 43.5, -83.0),
        ]
    )
    counties = _county_at(42.0, -83.0)

    # Act
    result = st.match_counties(counties, stations, n_nearest=3, radius_km=75.0)

    # Assert
    assert list(result["station"]) == ["S1", "S2", "S3"]
    assert result["distance_km"].tolist() == pytest.approx([11.12, 22.24, 33.36], rel=1e-3)
    assert not result["beyond_radius"].any()


def test_inverse_distance_weights_sum_to_one_per_county() -> None:
    # Arrange
    stations = _stations_at([("S1", 42.1, -83.0), ("S2", 42.2, -83.0), ("S3", 42.3, -83.0)])
    counties = _county_at(42.0, -83.0)

    # Act
    result = st.match_counties(counties, stations, n_nearest=3, radius_km=75.0)

    # Assert
    assert result["weight"].sum() == pytest.approx(1.0)
    w_near, w_mid = result["weight"].iloc[0], result["weight"].iloc[1]
    # Inverse distance: the 11 km station weighs twice the 22 km station.
    assert w_near / w_mid == pytest.approx(2.0, rel=1e-3)


def test_zero_distance_uses_one_km_floor() -> None:
    # Arrange
    # A station exactly at the population center (0 km) and one ~11 km away.
    stations = _stations_at([("CEN", 42.0, -83.0), ("OUT", 42.1, -83.0)])
    counties = _county_at(42.0, -83.0)

    # Act
    result = st.match_counties(counties, stations, n_nearest=3, radius_km=75.0)

    # Assert
    assert result["distance_km"].iloc[0] == pytest.approx(0.0, abs=1e-9)
    # The center station uses a 1 km floor: raw weights 1/1 and 1/11.12, normalized.
    expected_center = 1.0 / (1.0 + 1.0 / 11.1195)
    assert result["weight"].iloc[0] == pytest.approx(expected_center, rel=1e-3)
    assert result["weight"].sum() == pytest.approx(1.0)


def test_beyond_radius_keeps_single_nearest_and_warns(caplog: pytest.LogCaptureFixture) -> None:
    # Arrange
    # Both stations are ~167 km and ~222 km from the center, outside the 75 km radius.
    stations = _stations_at([("NEAR", 43.5, -83.0), ("FARTHER", 44.0, -83.0)])
    counties = _county_at(42.0, -83.0)

    # Act
    with caplog.at_level(logging.WARNING, logger="outage.ingest.stations"):
        result = st.match_counties(counties, stations, n_nearest=3, radius_km=75.0)

    # Assert
    assert list(result["station"]) == ["NEAR"]
    assert bool(result["beyond_radius"].iloc[0]) is True
    assert result["weight"].iloc[0] == pytest.approx(1.0)
    assert "no station within 75 km" in caplog.text


def test_match_counties_without_stations_raises() -> None:
    # Arrange
    stations = _stations_at([])
    counties = _county_at(42.0, -83.0)

    # Act / Assert
    with pytest.raises(ValueError, match="no weather stations"):
        st.match_counties(counties, stations, n_nearest=3, radius_km=75.0)


def test_reweight_drops_unavailable_stations_and_renormalizes() -> None:
    # Arrange
    county_stations = pd.DataFrame(
        {
            "county_fips": ["26163", "26163", "26163", "26161"],
            "station": ["DTW", "ACB", "TOL", "SBN"],
            "icao": ["KDTW", "KACB", "KTOL", "KSBN"],
            "distance_km": [16.0, 40.0, 94.0, 114.0],
            "weight": [0.5, 0.3, 0.2, 1.0],
            "beyond_radius": [False, False, False, True],
        }
    )
    available = ["DTW", "TOL", "SBN"]  # ACB has no data

    # Act
    result = st.reweight(county_stations, available)

    # Assert
    wayne = result[result["county_fips"] == "26163"]
    assert set(wayne["station"]) == {"DTW", "TOL"}
    assert wayne["weight"].sum() == pytest.approx(1.0)
    assert wayne["weight"].iloc[0] == pytest.approx(0.5 / 0.7)
    assert result.loc[result["county_fips"] == "26161", "weight"].iloc[0] == pytest.approx(1.0)


def test_reweight_drops_county_that_loses_every_station(caplog: pytest.LogCaptureFixture) -> None:
    # Arrange
    county_stations = pd.DataFrame(
        {
            "county_fips": ["26163", "26161"],
            "station": ["DTW", "SBN"],
            "icao": ["KDTW", "KSBN"],
            "distance_km": [16.0, 114.0],
            "weight": [1.0, 1.0],
            "beyond_radius": [False, True],
        }
    )

    # Act
    with caplog.at_level(logging.WARNING, logger="outage.ingest.stations"):
        result = st.reweight(county_stations, ["DTW"])

    # Assert
    assert list(result["county_fips"]) == ["26163"]
    assert "26161" in caplog.text


@responses.activate
def test_run_writes_outputs_with_buffer_and_archive_filters(
    cfg: Config, fixtures_dir: Path
) -> None:
    # Arrange
    _write_county_inputs(cfg)
    _register_geojson(cfg, fixtures_dir)

    # Act
    result = st.run(cfg)

    # Assert
    assert result == {"stations": 4, "counties_matched": 2}
    station_df = contracts.read_table(cfg.processed / "stations.parquet", "stations")
    # OLD ended in 2015 (dropped); CLE (~115 km) and MKE (~158 km) are outside the 50 km buffer.
    assert set(station_df["station"]) == {"DTW", "ACB", "TOL", "SBN"}
    assert set(station_df["icao"]) == {"KDTW", "KACB", "KTOL", "KSBN"}
    assert "archive_begin" in station_df.columns
    matches = contracts.read_table(cfg.processed / "county_stations.parquet", "county_stations")
    wayne = matches[matches["county_fips"] == "26163"]
    assert list(wayne["station"]) == ["DTW"]
    assert not bool(wayne["beyond_radius"].iloc[0])
    # Washtenaw has no station within 75 km, so its nearest (SBN, ~114 km) is used.
    washtenaw = matches[matches["county_fips"] == "26161"]
    assert list(washtenaw["station"]) == ["SBN"]
    assert bool(washtenaw["beyond_radius"].iloc[0]) is True


@responses.activate
def test_run_restricts_to_requested_stations(cfg: Config, fixtures_dir: Path) -> None:
    # Arrange
    _write_county_inputs(cfg)
    _register_geojson(cfg, fixtures_dir)

    # Act
    result = st.run(cfg, stations=["KDTW"])

    # Assert
    assert result == {"stations": 1, "counties_matched": 2}
    station_df = pd.read_parquet(cfg.processed / "stations.parquet")
    assert list(station_df["station"]) == ["DTW"]


@responses.activate
def test_run_reuses_existing_raw_geojson_without_fetching(cfg: Config, fixtures_dir: Path) -> None:
    # Arrange
    _write_county_inputs(cfg)
    raw_dir = cfg.raw / "weather" / "stations"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "MI_ASOS.geojson").write_text(
        (fixtures_dir / "stations" / "MI_ASOS.geojson").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    _register_geojson(cfg, fixtures_dir, networks=("OH_ASOS", "IN_ASOS", "WI_ASOS"))
    mi_url = _geo_url(cfg, "MI_ASOS")

    # Act
    result = st.run(cfg)

    # Assert
    assert not any(call.request.url == mi_url for call in responses.calls)
    assert result["stations"] == 4


@responses.activate
def test_run_falls_back_to_csv_when_geojson_fails(cfg: Config, fixtures_dir: Path) -> None:
    # Arrange
    _write_county_inputs(cfg)
    responses.add(responses.GET, _geo_url(cfg, "MI_ASOS"), status=404)
    responses.add(
        responses.GET,
        _csv_url(cfg, "MI_ASOS"),
        body=(fixtures_dir / "stations" / "MI_ASOS.csv").read_text(encoding="utf-8"),
        status=200,
        content_type="text/csv",
    )
    _register_geojson(cfg, fixtures_dir, networks=("OH_ASOS", "IN_ASOS", "WI_ASOS"))

    # Act
    result = st.run(cfg)

    # Assert
    assert result["stations"] == 4
    station_df = pd.read_parquet(cfg.processed / "stations.parquet")
    assert {"DTW", "ACB"} <= set(station_df["station"])
    assert (cfg.raw / "weather" / "stations" / "MI_ASOS.csv").exists()
    failure_log = (cfg.logs_dir / "failed_downloads.tsv").read_text(encoding="utf-8")
    assert _geo_url(cfg, "MI_ASOS") in failure_log


@responses.activate
def test_run_skips_network_when_geojson_and_csv_fail(
    cfg: Config, fixtures_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Arrange
    _write_county_inputs(cfg)
    _register_geojson(cfg, fixtures_dir, networks=("MI_ASOS", "IN_ASOS", "WI_ASOS"))
    responses.add(responses.GET, _geo_url(cfg, "OH_ASOS"), status=404)
    # The real IEM CSV endpoint answers with an HTML page, not a station table.
    responses.add(
        responses.GET,
        _csv_url(cfg, "OH_ASOS"),
        body="<!DOCTYPE html><html><body>IEM</body></html>",
        status=200,
        content_type="text/html",
    )

    # Act
    result = st.run(cfg)

    # Assert
    assert result == {"stations": 3, "counties_matched": 2}
    station_df = pd.read_parquet(cfg.processed / "stations.parquet")
    assert "TOL" not in set(station_df["station"])
    failure_log = (cfg.logs_dir / "failed_downloads.tsv").read_text(encoding="utf-8")
    assert failure_log.count("OH_ASOS") == 2
    assert "DOWNLOAD FAILED" in caplog.text


@responses.activate
def test_run_raises_when_no_network_can_be_loaded(cfg: Config) -> None:
    # Arrange
    _write_county_inputs(cfg)
    # Nothing is registered, so every request fails as a blocked connection.

    # Act / Assert
    with pytest.raises(RuntimeError, match="no weather station network"):
        st.run(cfg)


def test_run_missing_census_inputs_names_download_census(cfg: Config) -> None:
    # Arrange
    # No counties.parquet or county_shapes.geojson in the processed folder.

    # Act / Assert
    with pytest.raises(FileNotFoundError, match="download-census"):
        st.run(cfg)
