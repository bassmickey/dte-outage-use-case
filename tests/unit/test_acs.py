"""ACS year-built ingest, offline: median rules, Michigan parse, download and skip."""

from __future__ import annotations

import logging
import os
import time

import numpy as np
import pytest
import responses

from outage.contracts import read_table
from outage.ingest import acs

pytestmark = pytest.mark.unit

ACS_URL = (
    "https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF/"
    "data/5YRData/acsdt5y2023-b25034.dat"
)
RAW_NAME = "acsdt5y2023-b25034.dat"


def _counts(**by_bin_index: int) -> np.ndarray:
    """10 bin counts in table order (2020+ first, 1939- last), by index 0..9."""
    arr = np.zeros(10)
    for key, value in by_bin_index.items():
        arr[int(key[1:])] = value
    return arr


# --------------------------------------------------------------------------------------------
# Median year
# --------------------------------------------------------------------------------------------


def test_median_is_nan_without_units():
    # Arrange
    counts = np.zeros(10)

    # Act
    result = acs.median_year(counts)

    # Assert
    assert np.isnan(result)


def test_median_rejects_wrong_number_of_bins():
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="needs 10 bin counts"):
        acs.median_year([1, 2, 3])


def test_median_interpolates_inside_the_oldest_bin():
    # Arrange: all 50 units are "1939 or earlier", assumed 1920-1939; half sits at 1930
    counts = _counts(i9=50)

    # Act / Assert
    assert acs.median_year(counts) == pytest.approx(1930.0)


def test_median_exactly_on_a_bin_boundary_uses_the_upper_edge_of_the_lower_bin():
    # Arrange: 5 units in 1920-1939 and 5 in 1940-1949; half is 5, the end of the oldest bin
    counts = _counts(i9=5, i8=5)

    # Act / Assert
    assert acs.median_year(counts) == pytest.approx(1940.0)


def test_median_skips_empty_bins_before_the_median_bin():
    # Arrange: all 10 units are "2020 or later", assumed 2020-2023 (width 4); half is 2022
    counts = _counts(i0=10)

    # Act / Assert
    assert acs.median_year(counts) == pytest.approx(2022.0)


def test_median_inside_a_middle_decade():
    # Arrange: 5 (1920s), 5 (1940s), 10 (1950s), 10 (1960s), 10 (1970s), 20 (1980s), ...
    counts = _counts(i9=5, i8=5, i7=10, i6=10, i5=10, i4=20, i3=10, i2=15, i1=10, i0=5)

    # Act / Assert
    assert acs.median_year(counts) == pytest.approx(1985.0)


def test_median_of_a_list_is_accepted():
    # Arrange
    counts = [0, 0, 0, 0, 0, 0, 0, 0, 0, 10]

    # Act / Assert
    assert acs.median_year(counts) == pytest.approx(1930.0)


# --------------------------------------------------------------------------------------------
# Streamed parse of the summary file
# --------------------------------------------------------------------------------------------


def test_michigan_tracts_parsed_from_fixture(fixtures_dir):
    # Arrange
    path = fixtures_dir / "acs" / "b25034_sample.dat"

    # Act
    table = acs.read_michigan_tracts(path)

    # Assert
    assert list(table["tract_geoid"]) == ["26001000100", "26163000100", "26163000200"]
    assert list(table["county_fips"]) == ["26001", "26163", "26163"]
    assert list(table["units_total"]) == [100, 50, 0]
    assert table.loc[0, "built_1980_1989"] == 20
    assert table.loc[1, "built_1939_earlier"] == 50
    assert table["median_year_built"].iloc[0] == pytest.approx(1985.0)
    assert table["median_year_built"].iloc[1] == pytest.approx(1930.0)
    assert np.isnan(table["median_year_built"].iloc[2])


def test_bin_columns_sum_to_units_in_fixture(fixtures_dir):
    # Arrange
    table = acs.read_michigan_tracts(fixtures_dir / "acs" / "b25034_sample.dat")
    names = [name for name, *_ in acs.BIN_COLUMNS]

    # Act
    bin_sums = table[names].sum(axis=1).to_numpy()

    # Assert
    assert bin_sums.tolist() == table["units_total"].tolist()


def test_html_redirect_is_rejected_as_not_the_table(tmp_path):
    # Arrange: the Census API key page that the summary URL can return instead of the data
    path = tmp_path / RAW_NAME
    path.write_text("<html><body>missing_key</body></html>\n", encoding="utf-8")

    # Act / Assert
    with pytest.raises(ValueError, match="not the B25034 summary file"):
        acs.read_michigan_tracts(path)


def test_file_without_michigan_tracts_is_rejected(tmp_path):
    # Arrange: right header, but only a nation row
    header = "GEO_ID|" + "|".join(f"B25034_E{i:03d}|B25034_M{i:03d}" for i in range(1, 12))
    row = "0100000US|" + "|".join("1|1" for _ in range(11))
    path = tmp_path / RAW_NAME
    path.write_text(f"{header}\n{row}\n", encoding="utf-8")

    # Act / Assert
    with pytest.raises(ValueError, match="no Michigan tract rows"):
        acs.read_michigan_tracts(path)


# --------------------------------------------------------------------------------------------
# run(): download once, write the table, skip when current
# --------------------------------------------------------------------------------------------


@pytest.fixture
def acs_body(fixtures_dir) -> bytes:
    return (fixtures_dir / "acs" / "b25034_sample.dat").read_bytes()


@responses.activate
def test_run_downloads_and_writes_the_tract_table(cfg, acs_body):
    # Arrange
    responses.add(responses.GET, ACS_URL, body=acs_body, status=200)

    # Act
    summary = acs.run(cfg)

    # Assert
    assert summary == {"tracts": 3, "counties": 2}
    assert (cfg.raw / "acs" / RAW_NAME).read_bytes() == acs_body
    table = read_table(cfg.processed / acs.OUTPUT_NAME, "tract_year_built")
    assert list(table.columns)[:3] == ["tract_geoid", "county_fips", "units_total"]
    assert len(responses.calls) == 1


@responses.activate
def test_run_skips_when_output_is_newer_than_raw(cfg, acs_body):
    # Arrange
    responses.add(responses.GET, ACS_URL, body=acs_body, status=200)
    first = acs.run(cfg)
    calls_before = len(responses.calls)

    # Act
    second = acs.run(cfg)

    # Assert
    assert second == first
    assert len(responses.calls) == calls_before


@responses.activate
def test_run_rebuilds_when_raw_file_is_newer(cfg, acs_body):
    # Arrange: build once, then make the raw file newer than the output
    responses.add(responses.GET, ACS_URL, body=acs_body, status=200)
    acs.run(cfg)
    raw = cfg.raw / "acs" / RAW_NAME
    out = cfg.processed / acs.OUTPUT_NAME
    later = time.time() + 120
    os.utime(raw, (later, later))
    os.utime(out, (later - 60, later - 60))

    # Act
    summary = acs.run(cfg)

    # Assert: the table is rebuilt from the raw file that is already on disk (no new download)
    assert summary == {"tracts": 3, "counties": 2}
    assert len(responses.calls) == 1
    assert out.stat().st_mtime < later - 60  # rewritten now, not the value set above


@responses.activate
def test_run_raises_when_download_fails(cfg, caplog):
    # Arrange
    responses.add(responses.GET, ACS_URL, status=404)

    # Act / Assert
    with (
        caplog.at_level(logging.ERROR, logger="outage.net"),
        pytest.raises(RuntimeError, match="ACS download failed"),
    ):
        acs.run(cfg)
    assert not (cfg.processed / acs.OUTPUT_NAME).exists()
    failures = (cfg.logs_dir / "failed_downloads.tsv").read_text(encoding="utf-8")
    assert ACS_URL in failures
