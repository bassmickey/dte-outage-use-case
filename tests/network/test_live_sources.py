"""Live smoke tests: one small request per public source. Run with ``pytest -m network``.

Never run by the git hook or CI.
"""

import pytest

from outage.config import load_config
from outage.net import make_session, request_with_retry

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def session():
    s = make_session()
    yield s
    s.close()


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_figshare_api_lists_eaglei_files(session, cfg):
    # Arrange
    url = cfg.get("eaglei.figshare_api")
    # Act
    data = request_with_retry(session, url, max_attempts=3).json()
    # Assert
    names = {f["name"] for f in data["files"]}
    assert "MCC.csv" in names
    assert "eaglei_outages_2024.csv" in names


def test_census_county_centers_header(session, cfg):
    # Arrange
    url = cfg.get("census.county_centers_url")
    # Act
    resp = request_with_retry(session, url, headers={"Range": "bytes=0-200"}, max_attempts=3)
    # Assert
    assert "STATEFP" in resp.content.decode("utf-8-sig")


def test_ncei_listing_has_details_files(session, cfg):
    # Arrange
    url = cfg.get("storm_events.base_url")
    # Act
    text = request_with_retry(session, url, max_attempts=3).text
    # Assert
    assert "StormEvents_details-ftp_v1.0_d2024_c" in text


def test_iem_asos_one_day(session, cfg):
    # Arrange
    params = [
        ("station", "DTW"),
        ("data", "gust"),
        ("year1", 2024),
        ("month1", 7),
        ("day1", 15),
        ("year2", 2024),
        ("month2", 7),
        ("day2", 16),
        ("tz", "Etc/UTC"),
        ("format", "onlycomma"),
        ("missing", "empty"),
    ]
    # Act
    text = request_with_retry(session, cfg.get("asos.url"), params=params, max_attempts=3).text
    # Assert
    assert text.splitlines()[0].startswith("station,valid")
    assert len(text.splitlines()) > 20


def test_iem_nbs_one_run(session, cfg):
    # Arrange
    params = {"station": "KDTW", "model": "NBS", "runtime": "2024-07-15 13:00Z"}
    # Act
    data = request_with_retry(session, cfg.get("nbm.json_url"), params=params, max_attempts=3)
    # Assert
    payload = data.json()
    assert payload.get("data"), "expected forecast rows for one NBS run"
