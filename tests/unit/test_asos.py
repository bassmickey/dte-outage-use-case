"""Offline tests for ASOS ingestion: the IEM CGI is faked with ``responses`` callbacks."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest
import responses

from outage.config import Config
from outage.contracts import read_table, write_table
from outage.ingest import asos

pytestmark = pytest.mark.unit

ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
ASOS_PATTERN = re.compile(re.escape(ASOS_URL) + r".*")
HEADER = (
    "station,valid,lon,lat,tmpf,dwpf,relh,drct,sknt,gust,peak_wind_gust,p01i,wxcodes,"
    "ice_accretion_1hr,snowdepth"
)
HELP_HTML = """<html><script>var x = 1;</script><h2>CGI Arguments</h2><table>
<tr><td>data</td><td>array or null</td></tr>
<tr><td>report_type</td><td>Multi-Params or CSV value</td></tr>
<tr><td>station</td><td>array or null</td></tr>
<tr><td>tz</td><td>string</td></tr>
</table></html>"""


@pytest.fixture
def sample_text(fixtures_dir: Path) -> str:
    """Recorded IEM response for DTW (2024-01-12/13 and 2024-07-15), trimmed."""
    return (fixtures_dir / "asos" / "DTW_sample.csv").read_text(encoding="utf-8")


class FakeIEM:
    """Stands in for the IEM CGI: answers the help page and one CSV per station-year."""

    def __init__(
        self,
        body: str = "",
        bodies: dict[str, str] | None = None,
        fail: tuple[str, ...] = (),
        status_queue: tuple[int, ...] = (),
        help_status: int = 200,
    ) -> None:
        self.body = body
        self.bodies = bodies or {}
        self.fail = set(fail)
        self.status_queue = list(status_queue)
        self.help_status = help_status
        self.urls: list[str] = []

    def __call__(self, request):
        self.urls.append(request.url)
        if request.url.endswith("?help"):
            return (self.help_status, {}, HELP_HTML)
        if self.status_queue:
            return (self.status_queue.pop(0), {}, "busy")
        station = parse_qs(urlsplit(request.url).query)["station"][0]
        if station in self.fail:
            return (404, {}, "no such endpoint")
        if station in self.bodies:
            return (200, {}, self.bodies[station])
        return (200, {}, re.sub(r"(?m)^DTW,", f"{station},", self.body))

    def data_urls(self) -> list[str]:
        return [u for u in self.urls if not u.endswith("?help")]


def _serve(fake: FakeIEM) -> responses.RequestsMock:
    mock = responses.RequestsMock(assert_all_requests_are_fired=False)
    mock.add_callback(responses.GET, ASOS_PATTERN, callback=fake)
    return mock


def _run(cfg: Config, fake: FakeIEM, **kwargs) -> tuple[dict, list[float]]:
    sleeps: list[float] = []
    with _serve(fake):
        result = asos.run(cfg, sleep=sleeps.append, **kwargs)
    return result, sleeps


def _county_stations(cfg: Config, stations: list[str]) -> None:
    table = pd.DataFrame(
        {
            "county_fips": ["26163"] * len(stations),
            "station": stations,
            "icao": [f"K{s}" for s in stations],
            "distance_km": [10.0] * len(stations),
            "weight": [1.0] * len(stations),
        }
    )
    write_table(table, cfg.processed / "county_stations.parquet", "county_stations")


def _row(
    valid: str = "2024-01-12 12:10",
    *,
    tmpf: str = "33",
    dwpf: str = "30",
    sknt: str = "10",
    gust: str = "",
    peak: str = "",
    p01i: str = "0.00",
    wx: str = "",
    ice: str = "",
    snow: str = "",
) -> str:
    fields = [valid, "-83.33", "42.23", tmpf, dwpf, "85", "90", sknt, gust, peak, p01i, wx, ice]
    return ",".join(["DTW", *fields, snow])


def _csv(path: Path, *rows: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([HEADER, *rows]) + "\n", encoding="utf-8")
    return path


def _hourly_of(tmp_path: Path, *rows: str) -> pd.DataFrame:
    obs = asos.parse_asos(_csv(tmp_path / "obs.csv", *rows))
    return asos.to_hourly(obs).set_index("valid_time")


HOUR_12 = pd.Timestamp("2024-01-12 12:00", tz="UTC")
HOUR_13 = pd.Timestamp("2024-01-12 13:00", tz="UTC")


# ---- parsing and hourly conversion ------------------------------------------------------


def test_parse_asos_reads_recorded_sample(fixtures_dir: Path) -> None:
    # Arrange
    sample = fixtures_dir / "asos" / "DTW_sample.csv"
    # Act
    obs = asos.parse_asos(sample)
    # Assert
    assert len(obs) == 126
    assert set(obs["station"]) == {"DTW"}
    assert str(obs["valid_time"].dt.tz) == "UTC"
    assert obs["valid_time"].min() == pd.Timestamp("2024-01-12 00:14", tz="UTC")
    assert obs["sknt"].dtype == "float64"
    assert obs["wxcodes"].notna().all()


def test_parse_asos_empty_file_gives_empty_frame(tmp_path: Path) -> None:
    # Arrange
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    # Act
    obs = asos.parse_asos(empty)
    # Assert
    assert obs.empty
    assert "valid_time" in obs.columns and "gust" in obs.columns


def test_parse_asos_requires_valid_column(tmp_path: Path) -> None:
    # Arrange
    bad = tmp_path / "bad.csv"
    bad.write_text("station,tmpf\nDTW,70\n", encoding="utf-8")
    # Act
    with pytest.raises(ValueError, match="valid") as excinfo:
        asos.parse_asos(bad)
    # Assert
    assert "bad.csv" in str(excinfo.value)


def test_gust_is_larger_of_gust_and_peak_wind_gust(tmp_path: Path) -> None:
    # Arrange
    rows = [
        _row("2024-01-12 12:10", gust="20", peak="30"),
        _row("2024-01-12 13:10", gust="", peak="25"),
        _row("2024-01-12 14:10", gust="", peak=""),
    ]
    # Act
    hourly = _hourly_of(tmp_path, *rows)
    # Assert
    assert hourly.loc[HOUR_12, "gust_max_mph"] == pytest.approx(30 * 1.15078)
    assert hourly.loc[HOUR_13, "gust_max_mph"] == pytest.approx(25 * 1.15078)
    assert pd.isna(hourly.loc[pd.Timestamp("2024-01-12 14:00", tz="UTC"), "gust_max_mph"])


def test_knots_convert_to_mph_for_mean_wind(tmp_path: Path) -> None:
    # Arrange
    rows = [_row("2024-01-12 12:10", sknt="10"), _row("2024-01-12 12:40", sknt="20")]
    # Act
    hourly = _hourly_of(tmp_path, *rows)
    # Assert
    assert hourly.loc[HOUR_12, "wind_mean_mph"] == pytest.approx(15 * 1.15078)


def test_recorded_gust_converts_to_mph(sample_text: str, tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "DTW_2024.csv"
    path.write_text(sample_text, encoding="utf-8")
    # Act
    hourly = asos.to_hourly(asos.parse_asos(path)).set_index("valid_time")
    # Assert
    # The 2024-01-12 15:53 UTC report carries gust 26 kt and peak_wind_gust 26 kt.
    assert hourly.loc[pd.Timestamp("2024-01-12 15:00", tz="UTC"), "gust_max_mph"] == pytest.approx(
        26 * 1.15078
    )


def test_fzra_and_fzdz_flag_freezing_precipitation(tmp_path: Path) -> None:
    # Arrange
    rows = [
        _row("2024-01-12 12:10", wx="-FZRA BR"),
        _row("2024-01-12 13:10", wx="FZDZ"),
        _row("2024-01-12 14:10", wx="+SN FG"),
    ]
    # Act
    hourly = _hourly_of(tmp_path, *rows)
    # Assert
    assert list(hourly["fzra"]) == [1, 1, 0]
    assert hourly["fzra"].dtype == "int64"


def test_missing_values_stay_null_and_empty_hours_are_absent(tmp_path: Path) -> None:
    # Arrange
    rows = [
        _row("2024-01-12 12:10", tmpf="", dwpf="30"),
        _row("2024-01-12 13:10"),
        _row("2024-01-12 15:10"),
    ]
    # Act
    hourly = _hourly_of(tmp_path, *rows)
    # Assert
    assert list(hourly.index) == [
        HOUR_12,
        HOUR_13,
        pd.Timestamp("2024-01-12 15:00", tz="UTC"),
    ]
    assert pd.isna(hourly.loc[HOUR_12, "temp_f"])
    assert hourly.loc[HOUR_12, "dewpoint_f"] == pytest.approx(30.0)


def test_trace_precip_becomes_0001_and_missing_marker_is_null(tmp_path: Path) -> None:
    # Arrange
    rows = [_row("2024-01-12 12:10", p01i="T"), _row("2024-01-12 13:10", p01i="M")]
    # Act
    hourly = _hourly_of(tmp_path, *rows)
    # Assert
    assert hourly.loc[HOUR_12, "precip_in"] == pytest.approx(0.0001)
    assert pd.isna(hourly.loc[HOUR_13, "precip_in"])


def test_hourly_floors_to_the_hour_and_takes_max_precip(tmp_path: Path) -> None:
    # Arrange
    rows = [
        _row("2024-01-12 12:10", p01i="0.02"),
        _row("2024-01-12 12:50", p01i="0.05"),
        _row("2024-01-12 13:05", p01i="0.01", ice="0.10", snow="4"),
    ]
    # Act
    hourly = _hourly_of(tmp_path, *rows)
    # Assert
    assert list(hourly.index) == [HOUR_12, HOUR_13]
    assert hourly.loc[HOUR_12, "precip_in"] == pytest.approx(0.05)
    assert hourly.loc[HOUR_13, "ice_accretion_in"] == pytest.approx(0.10)
    assert hourly.loc[HOUR_13, "snowdepth_in"] == pytest.approx(4.0)


def test_to_hourly_of_empty_observations_is_empty_contract_table() -> None:
    # Arrange
    obs = asos._empty_observations()
    # Act
    hourly = asos.to_hourly(obs)
    # Assert
    assert hourly.empty
    assert list(hourly.columns) == list(asos.OBS_COLUMNS)
    assert hourly["fzra"].dtype == "int64"


def test_parse_help_parameters_reads_argument_names() -> None:
    # Arrange
    html_text = HELP_HTML
    # Act
    names = asos.parse_help_parameters(html_text)
    # Assert
    assert names == ["data", "report_type", "station", "tz"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("KDTW", "DTW"), ("kdtw", "DTW"), ("DTW", "DTW"), (" PTK ", "PTK"), ("KMKG", "MKG")],
)
def test_normalize_station_strips_leading_k(raw: str, expected: str) -> None:
    # Arrange
    value = raw
    # Act
    result = asos.normalize_station(value)
    # Assert
    assert result == expected


# ---- run: requests, retries, skips and outputs -------------------------------------------


def test_run_requests_one_csv_per_station_year(cfg: Config, sample_text: str) -> None:
    # Arrange
    _county_stations(cfg, ["DTW", "PTK"])
    fake = FakeIEM(body=sample_text)
    # Act
    result, sleeps = _run(cfg, fake, years=[2024])
    # Assert
    data = fake.data_urls()
    assert len(data) == 2
    query = parse_qs(urlsplit(data[0]).query)
    assert query["station"] == ["DTW"]
    assert query["data"] == list(cfg.get("asos.variables"))
    assert query["report_type"] == ["3", "4"]
    assert query["year1"] == ["2024"] and query["month1"] == ["1"] and query["day1"] == ["1"]
    assert query["year2"] == ["2025"] and query["month2"] == ["1"] and query["day2"] == ["1"]
    assert query["tz"] == ["Etc/UTC"]
    assert query["format"] == ["onlycomma"]
    assert query["latlon"] == ["yes"]
    assert query["missing"] == ["empty"]
    assert (cfg.raw / "weather" / "asos" / "DTW_2024.csv").is_file()
    assert result["files"] == 2 and result["failed"] == 0
    assert result["stations_without_data"] == []
    assert len(sleeps) == 3  # help page, then one pause after each data request


def test_run_logs_help_parameters_once(cfg: Config, sample_text: str, caplog) -> None:
    # Arrange
    caplog.set_level(logging.INFO, logger="outage.ingest.asos")
    _county_stations(cfg, ["DTW"])
    fake = FakeIEM(body=sample_text)
    # Act
    _run(cfg, fake, years=[2024])
    # Assert
    assert "IEM ASOS help page parameters: data, report_type, station, tz" in caplog.text
    assert sum(1 for u in fake.urls if u.endswith("?help")) == 1


def test_help_page_failure_does_not_stop_the_run(cfg: Config, sample_text: str, caplog) -> None:
    # Arrange
    caplog.set_level(logging.WARNING, logger="outage.ingest.asos")
    _county_stations(cfg, ["DTW"])
    fake = FakeIEM(body=sample_text, help_status=404)
    # Act
    result, _ = _run(cfg, fake, years=[2024])
    # Assert
    assert "could not read the IEM ASOS help page" in caplog.text
    assert result["files"] == 1 and result["failed"] == 0


def test_503_is_retried_then_succeeds(cfg: Config, sample_text: str) -> None:
    # Arrange
    _county_stations(cfg, ["DTW"])
    fake = FakeIEM(body=sample_text, status_queue=(503,))
    # Act
    result, sleeps = _run(cfg, fake, years=[2024])
    # Assert
    assert len(fake.data_urls()) == 2
    assert result["files"] == 1 and result["failed"] == 0
    assert len(sleeps) == 3  # pause after help, retry backoff, pause after the data request
    assert (cfg.raw / "weather" / "asos" / "DTW_2024.csv").is_file()


def test_failed_request_is_logged_and_loop_continues(cfg: Config, sample_text: str) -> None:
    # Arrange
    _county_stations(cfg, ["DTW", "PTK"])
    fake = FakeIEM(body=sample_text, fail=("DTW",))
    # Act
    result, _ = _run(cfg, fake, years=[2024])
    # Assert
    assert result["failed"] == 1 and result["files"] == 1
    assert (cfg.raw / "weather" / "asos" / "PTK_2024.csv").is_file()
    tsv = (cfg.logs_dir / "failed_downloads.tsv").read_text(encoding="utf-8")
    assert ASOS_URL in tsv and "HTTP 404" in tsv and "asos" in tsv


def test_existing_raw_file_is_not_requested_again(cfg: Config, sample_text: str) -> None:
    # Arrange
    _county_stations(cfg, ["DTW", "PTK"])
    raw = cfg.raw / "weather" / "asos" / "DTW_2024.csv"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(sample_text, encoding="utf-8")
    fake = FakeIEM(body=sample_text)
    # Act
    result, _ = _run(cfg, fake, years=[2024])
    # Assert
    data = fake.data_urls()
    assert len(data) == 1
    assert parse_qs(urlsplit(data[0]).query)["station"] == ["PTK"]
    assert result["files"] == 2


def test_existing_cached_parquet_is_used_without_download(cfg: Config, sample_text: str) -> None:
    # Arrange
    _county_stations(cfg, ["DTW"])
    cached = asos.to_hourly(asos._empty_observations())
    cache = cfg.interim / "asos" / "DTW_2024.parquet"
    cache.parent.mkdir(parents=True, exist_ok=True)
    write_table(cached, cache, "obs_hourly")
    fake = FakeIEM(body=sample_text)
    # Act
    result, _ = _run(cfg, fake, years=[2024])
    # Assert
    assert fake.data_urls() == []
    assert result["files"] == 1
    assert result["stations_without_data"] == ["DTW"]


def test_station_list_of_known_ids_logs_no_warning(cfg: Config, sample_text: str, caplog) -> None:
    # Arrange
    caplog.set_level(logging.WARNING, logger="outage.ingest.asos")
    _county_stations(cfg, ["DTW", "PTK"])
    fake = FakeIEM(body=sample_text)
    # Act
    result, _ = _run(cfg, fake, years=[2024], stations=["PTK"])
    # Assert
    assert "not in county_stations" not in caplog.text
    assert parse_qs(urlsplit(fake.data_urls()[0]).query)["station"] == ["PTK"]
    assert result["files"] == 1


def test_station_filter_accepts_k_prefixed_ids(cfg: Config, sample_text: str, caplog) -> None:
    # Arrange
    caplog.set_level(logging.WARNING, logger="outage.ingest.asos")
    _county_stations(cfg, ["DTW", "PTK"])
    fake = FakeIEM(body=sample_text)
    # Act
    result, _ = _run(cfg, fake, years=[2024], stations="KDTW, XYZ")
    # Assert
    data = fake.data_urls()
    assert len(data) == 1
    assert parse_qs(urlsplit(data[0]).query)["station"] == ["DTW"]
    assert "XYZ" in caplog.text
    assert result["files"] == 1


def test_missing_county_stations_names_download_weather(cfg: Config) -> None:
    # Arrange
    missing = cfg.processed / "county_stations.parquet"
    assert not missing.exists()
    # Act
    with pytest.raises(FileNotFoundError, match="download-weather") as excinfo:
        asos.run(cfg, years=[2024], sleep=lambda _s: None)
    # Assert
    assert "county_stations.parquet" in str(excinfo.value)


def test_default_years_come_from_config(cfg: Config, sample_text: str) -> None:
    # Arrange
    _county_stations(cfg, ["DTW"])
    fake = FakeIEM(body=sample_text)
    # Act
    result, _ = _run(cfg, fake)
    # Assert
    years = sorted(int(parse_qs(urlsplit(u).query)["year1"][0]) for u in fake.data_urls())
    assert years == list(cfg.get("years.weather"))
    assert result["files"] == len(years)


def test_years_string_is_parsed(cfg: Config, sample_text: str) -> None:
    # Arrange
    _county_stations(cfg, ["DTW"])
    fake = FakeIEM(body=sample_text)
    # Act
    result, _ = _run(cfg, fake, years="2023-2024")
    # Assert
    years = sorted(int(parse_qs(urlsplit(u).query)["year1"][0]) for u in fake.data_urls())
    assert years == [2023, 2024]
    assert result["files"] == 2


def test_station_without_data_is_reported(cfg: Config, sample_text: str, caplog) -> None:
    # Arrange
    caplog.set_level(logging.WARNING, logger="outage.ingest.asos")
    _county_stations(cfg, ["DTW", "PTK"])
    fake = FakeIEM(bodies={"PTK": HEADER + "\n"}, body=sample_text)
    # Act
    result, _ = _run(cfg, fake, years=[2024])
    # Assert
    assert result["stations_without_data"] == ["PTK"]
    assert result["rows"] > 0
    assert "no ASOS observations for station PTK" in caplog.text


def test_unparseable_download_is_deleted_and_counted_failed(
    cfg: Config, sample_text: str, caplog
) -> None:
    # Arrange
    caplog.set_level(logging.ERROR, logger="outage.ingest.asos")
    _county_stations(cfg, ["DTW", "PTK"])
    fake = FakeIEM(bodies={"DTW": "station,tmpf\nDTW,70\n"}, body=sample_text)
    # Act
    result, _ = _run(cfg, fake, years=[2024])
    # Assert
    assert result["failed"] == 1 and result["files"] == 1
    assert not (cfg.raw / "weather" / "asos" / "DTW_2024.csv").exists()
    assert "could not parse" in caplog.text


def test_run_writes_merged_obs_hourly_table(cfg: Config, sample_text: str, tmp_path: Path) -> None:
    # Arrange
    _county_stations(cfg, ["DTW", "PTK"])
    sample = tmp_path / "sample.csv"
    sample.write_text(sample_text, encoding="utf-8")
    per_station_rows = len(asos.to_hourly(asos.parse_asos(sample)))
    fake = FakeIEM(body=sample_text)
    # Act
    result, _ = _run(cfg, fake, years=[2023, 2024])
    # Assert
    merged = read_table(cfg.processed / "obs_hourly.parquet", "obs_hourly")
    assert len(merged) == 4 * per_station_rows
    assert result["rows"] == len(merged)
    assert set(merged["station"]) == {"DTW", "PTK"}
    assert str(merged["valid_time"].dt.tz) == "UTC"
    assert merged["station"].is_monotonic_increasing


def test_no_matching_stations_writes_empty_table(cfg: Config, sample_text: str) -> None:
    # Arrange
    _county_stations(cfg, ["DTW"])
    fake = FakeIEM(body=sample_text)
    # Act
    result, _ = _run(cfg, fake, years=[2024], stations=["ZZZ"])
    # Assert
    assert fake.data_urls() == []
    assert result == {"files": 0, "failed": 0, "rows": 0, "stations_without_data": []}
    assert len(read_table(cfg.processed / "obs_hourly.parquet", "obs_hourly")) == 0
