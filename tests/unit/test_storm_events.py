"""Storm Events ingest: file selection, parsing, time zones, damage text, downloads (offline)."""

from __future__ import annotations

import csv
import gzip
import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import responses

from outage.ingest import storm_events as se

pytestmark = pytest.mark.unit

DETAILS_2023 = "StormEvents_details-ftp_v1.0_d2023_c20231201.csv.gz"
DETAILS_2024 = "StormEvents_details-ftp_v1.0_d2024_c20250301.csv.gz"

LISTING = """<html><body><pre>
<a href="StormEvents_details-ftp_v1.0_d2023_c20231201.csv.gz">new</a>
<a href="StormEvents_details-ftp_v1.0_d2024_c20250301.csv.gz">2024</a>
<a href="StormEvents_locations-ftp_v1.0_d2023_c20231201.csv.gz">locations</a>
<a href="StormEvents_details-ftp_v1.0_d2023_c20230101.csv.gz">old</a>
</pre></body></html>"""

HEADER = [
    "STATE",
    "CZ_TYPE",
    "CZ_FIPS",
    "CZ_NAME",
    "EVENT_TYPE",
    "BEGIN_DATE_TIME",
    "END_DATE_TIME",
    "CZ_TIMEZONE",
    "MAGNITUDE",
    "MAGNITUDE_TYPE",
    "DAMAGE_PROPERTY",
]

# Michigan rows: county (C) and zone (Z), EST and CST, blank end time, blank zone, damage K/M/B/0.
# Dropped: unparseable begin time and blank CZ_FIPS. Excluded: Ohio.
ROWS = [
    [
        "MICHIGAN",
        "C",
        "93",
        "LIVINGSTON",
        "Thunderstorm Wind",
        "26-JUL-23 13:50:00",
        "26-JUL-23 13:55:00",
        "EST-5",
        "56.00",
        "EG",
        "10.00K",
    ],
    [
        "MICHIGAN",
        "Z",
        "5",
        "MARQUETTE",
        "Winter Storm",
        "03-FEB-23 00:00:00",
        "03-FEB-23 12:00:00",
        "CST-6",
        "",
        "",
        "1.5M",
    ],
    ["MICHIGAN", "C", "163", "WAYNE", "Hail", "09-SEP-23 14:00:00", "", "EST-5", "1.00", "", "2B"],
    [
        "MICHIGAN",
        "C",
        "5",
        "ALCONA",
        "Flood",
        "01-JUN-23 08:00:00",
        "01-JUN-23 09:00:00",
        "",
        "",
        "",
        "0.00K",
    ],
    ["MICHIGAN", "C", "7", "ALLEGAN", "Heavy Rain", "not a date", "", "EST-5", "", "", "5.00K"],
    ["MICHIGAN", "C", "", "ALGER", "Heavy Snow", "02-JAN-23 10:00:00", "", "EST-5", "", "", ""],
    ["OHIO", "C", "1", "ADAMS", "Hail", "09-SEP-23 14:00:00", "", "EST-5", "1.00", "", "5.00K"],
]


def write_details(path: Path, rows: list[list[str]]) -> Path:
    """Write a small gzipped details CSV with the columns the ingest reads."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(HEADER)
    writer.writerows(rows)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())
    return path


def details_bytes(tmp_path: Path) -> bytes:
    """Gzipped details file bytes for HTTP mocks."""
    return write_details(tmp_path / "details.csv.gz", ROWS).read_bytes()


def test_newest_files_picks_highest_creation_per_year():
    # Arrange
    listing = LISTING
    # Act
    picked = se.newest_files(listing)
    # Assert
    assert picked == {2023: DETAILS_2023, 2024: DETAILS_2024}


def test_newest_files_honors_year_filter():
    # Arrange
    listing = LISTING
    # Act
    picked = se.newest_files(listing, [2024, 2030])
    # Assert
    assert picked == {2024: DETAILS_2024}


def test_newest_files_returns_nothing_for_empty_listing():
    # Arrange
    listing = "<html></html>"
    # Act
    picked = se.newest_files(listing, [2023])
    # Assert
    assert picked == {}


@pytest.mark.parametrize(
    ("zone", "expected"),
    [("EST-5", -5), ("CST-6", -6), ("", -5), ("bogus", -5), (np.nan, -5)],
)
def test_utc_offset_hours_reads_sign_and_defaults(zone, expected):
    # Arrange
    value = zone
    # Act
    offset = se.utc_offset_hours(value)
    # Assert
    assert offset == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("10.00K", 10_000.0),
        ("1.5M", 1_500_000.0),
        ("2B", 2_000_000_000.0),
        ("0.00K", 0.0),
        ("750", 750.0),
        ("3k", 3_000.0),
        ("garbage", math.nan),
        ("", math.nan),
        (np.nan, math.nan),
    ],
)
def test_parse_damage_expands_suffixes(text, expected):
    # Arrange
    value = text
    # Act
    dollars = se.parse_damage(value)
    # Assert
    if math.isnan(expected):
        assert math.isnan(dollars)
    else:
        assert dollars == pytest.approx(expected)


def test_parse_details_filters_state_and_converts_columns(tmp_path):
    # Arrange
    path = write_details(tmp_path / "details.csv.gz", ROWS)
    # Act
    table = se.parse_details(path, "MICHIGAN")
    # Assert
    assert list(table.columns) == [
        "begin_ts",
        "end_ts",
        "cz_type",
        "cz_fips",
        "county_fips",
        "cz_name",
        "event_type",
        "magnitude",
        "magnitude_type",
        "damage_property",
    ]
    assert len(table) == 4  # Ohio, bad begin time and blank CZ_FIPS are excluded
    assert set(table["cz_name"]) == {"LIVINGSTON", "MARQUETTE", "WAYNE", "ALCONA"}
    assert str(table["begin_ts"].dt.tz) == "UTC"
    assert table["cz_fips"].dtype == np.int64


def test_parse_details_applies_each_rows_utc_offset(tmp_path):
    # Arrange
    path = write_details(tmp_path / "details.csv.gz", ROWS)
    # Act
    table = se.parse_details(path, "MICHIGAN").set_index("cz_name")
    # Assert
    assert table.loc["LIVINGSTON", "begin_ts"] == pd.Timestamp("2023-07-26 18:50", tz="UTC")
    assert table.loc["LIVINGSTON", "end_ts"] == pd.Timestamp("2023-07-26 18:55", tz="UTC")
    assert table.loc["MARQUETTE", "begin_ts"] == pd.Timestamp("2023-02-03 06:00", tz="UTC")
    assert table.loc["MARQUETTE", "end_ts"] == pd.Timestamp("2023-02-03 18:00", tz="UTC")
    assert table.loc["WAYNE", "begin_ts"] == pd.Timestamp("2023-09-09 19:00", tz="UTC")
    # Blank zone falls back to UTC-5.
    assert table.loc["ALCONA", "begin_ts"] == pd.Timestamp("2023-06-01 13:00", tz="UTC")


def test_parse_details_fills_missing_end_and_maps_county_fips(tmp_path):
    # Arrange
    path = write_details(tmp_path / "details.csv.gz", ROWS)
    # Act
    table = se.parse_details(path, "MICHIGAN").set_index("cz_name")
    # Assert
    assert table.loc["WAYNE", "end_ts"] == table.loc["WAYNE", "begin_ts"]
    assert table.loc["LIVINGSTON", "county_fips"] == "26093"
    assert table.loc["WAYNE", "county_fips"] == "26163"
    assert table.loc["ALCONA", "county_fips"] == "26005"
    assert pd.isna(table.loc["MARQUETTE", "county_fips"])  # zone rows have no county


def test_parse_details_converts_magnitude_and_damage(tmp_path):
    # Arrange
    path = write_details(tmp_path / "details.csv.gz", ROWS)
    # Act
    table = se.parse_details(path, "MICHIGAN").set_index("cz_name")
    # Assert
    assert table.loc["LIVINGSTON", "magnitude"] == pytest.approx(56.0)
    assert table.loc["LIVINGSTON", "magnitude_type"] == "EG"
    assert pd.isna(table.loc["MARQUETTE", "magnitude"])
    assert pd.isna(table.loc["MARQUETTE", "magnitude_type"])
    assert table.loc["LIVINGSTON", "damage_property"] == pytest.approx(10_000.0)
    assert table.loc["MARQUETTE", "damage_property"] == pytest.approx(1_500_000.0)
    assert table.loc["WAYNE", "damage_property"] == pytest.approx(2_000_000_000.0)
    assert table.loc["ALCONA", "damage_property"] == pytest.approx(0.0)


@responses.activate
def test_run_downloads_parses_and_writes_table(cfg, tmp_path):
    # Arrange
    base = cfg.get("storm_events.base_url")
    responses.add(responses.GET, base, body=LISTING, status=200)
    responses.add(responses.GET, base + DETAILS_2023, body=details_bytes(tmp_path))
    responses.add(responses.GET, base + DETAILS_2024, status=404)
    # Act
    result = se.run(cfg, years=[2023, 2024, 2025])
    # Assert
    assert result == {"rows": 4, "years": {2023: 4}}
    written = pd.read_parquet(cfg.processed / "storm_events.parquet")
    assert len(written) == 4
    assert (cfg.raw / "storm_events" / DETAILS_2023).is_file()
    failures = (cfg.logs_dir / "failed_downloads.tsv").read_text(encoding="utf-8")
    assert DETAILS_2024 in failures


@responses.activate
def test_run_skips_failed_year_and_keeps_others(cfg, tmp_path):
    # Arrange
    base = cfg.get("storm_events.base_url")
    responses.add(responses.GET, base, body=LISTING, status=200)
    responses.add(responses.GET, base + DETAILS_2023, status=404)
    responses.add(responses.GET, base + DETAILS_2024, body=details_bytes(tmp_path))
    # Act
    result = se.run(cfg, years=[2023, 2024])
    # Assert
    assert result == {"rows": 4, "years": {2024: 4}}
    assert not (cfg.raw / "storm_events" / DETAILS_2023).exists()


@responses.activate
def test_run_uses_configured_years_when_none_given(cfg, tmp_path):
    # Arrange
    base = cfg.get("storm_events.base_url")
    listing_2023_only = '<a href="StormEvents_details-ftp_v1.0_d2023_c20231201.csv.gz">x</a>'
    responses.add(responses.GET, base, body=listing_2023_only, status=200)
    responses.add(responses.GET, base + DETAILS_2023, body=details_bytes(tmp_path))
    # Act
    result = se.run(cfg)
    # Assert
    assert result == {"rows": 4, "years": {2023: 4}}


@responses.activate
def test_run_writes_nothing_when_every_download_fails(cfg):
    # Arrange
    base = cfg.get("storm_events.base_url")
    responses.add(responses.GET, base, body=LISTING, status=200)
    responses.add(responses.GET, base + DETAILS_2024, status=404)
    # Act
    result = se.run(cfg, years=[2024])
    # Assert
    assert result == {"rows": 0, "years": {}}
    assert not (cfg.processed / "storm_events.parquet").exists()
