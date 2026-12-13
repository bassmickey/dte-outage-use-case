"""Offline tests for the EAGLE-I ingest: schema detection, Michigan filter, aux tables, run()."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import requests
import responses

from outage.config import Config
from outage.contracts import read_table, validate, write_table
from outage.ingest.eaglei import (
    _fetch,
    detect_columns,
    extract_michigan,
    file_table,
    parse_coverage,
    parse_mcc,
    run,
)

pytestmark = pytest.mark.unit

MI_STATES = ["Michigan", "MI"]
OLD_2023 = "eaglei_outages_2023.csv"
NEW_2018 = "eaglei_outages_2018.csv"
TEMPLATE = "https://ndownloader.figshare.com/files/{id}"
API_URL = "https://api.figshare.com/v2/articles/24237376"


def _fixture(fixtures_dir: Path, name: str) -> bytes:
    return (fixtures_dir / "eaglei" / name).read_bytes()


def _aux_bodies(fixtures_dir: Path) -> dict[str, bytes]:
    return {
        "MCC.csv": _fixture(fixtures_dir, "MCC.csv"),
        "coverage_history.csv": _fixture(fixtures_dir, "coverage_history.csv"),
        "DQI.csv": _fixture(fixtures_dir, "DQI.csv"),
    }


def _serve(cfg: Config, bodies: dict[str, bytes]) -> None:
    """Register the Figshare API and every config download URL.

    Names in ``bodies`` return those bytes and report their real size in the API listing. Every
    other name answers 404, so a request for it fails.
    """
    template = str(cfg.get("eaglei.download_url_template"))
    entries = [*cfg.get("eaglei.files").values(), *cfg.get("eaglei.aux_files").values()]
    files = []
    for entry in entries:
        url = template.format(id=entry["id"])
        body = bodies.get(entry["name"])
        size = len(body) if body is not None else 1
        files.append({"name": entry["name"], "id": entry["id"], "size": size, "download_url": url})
        if body is None:
            responses.add(responses.GET, url, status=404)
        else:
            responses.add(responses.GET, url, body=body)
    responses.add(responses.GET, API_URL, json={"files": files})


def _mi_frame(rows: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fips_code": ["26163"] * rows,
            "county": ["Wayne"] * rows,
            "state": ["Michigan"] * rows,
            "customers_out": [1.0] * rows,
            "ts": pd.Series(pd.to_datetime(["2023-01-01 00:00:00"] * rows)).dt.tz_localize("UTC"),
        }
    )


def test_detect_columns_maps_sum_schema() -> None:
    # Arrange
    names = ["fips_code", "county", "state", "sum", "run_start_time"]

    # Act
    found = detect_columns(names)

    # Assert
    assert found == {
        "fips_code": "fips_code",
        "county": "county",
        "state": "state",
        "customers_out": "sum",
        "ts": "run_start_time",
    }


def test_detect_columns_maps_customers_out_schema_ignoring_case() -> None:
    # Arrange
    names = ["FIPS_CODE", "County", " State ", "Customers_Out", "Run_Start_Time", "total"]

    # Act
    found = detect_columns(names)

    # Assert
    assert found["customers_out"] == "Customers_Out"
    assert found["ts"] == "Run_Start_Time"
    assert found["state"] == " State "


def test_detect_columns_raises_when_customer_column_missing() -> None:
    # Arrange
    names = ["fips_code", "county", "state", "run_start_time"]

    # Act / Assert
    with pytest.raises(ValueError, match="customers_out"):
        detect_columns(names)


def test_extract_michigan_sum_schema_keeps_both_state_spellings(fixtures_dir: Path) -> None:
    # Arrange
    csv_path = fixtures_dir / "eaglei" / "old_sum_2023.csv"

    # Act
    frame = extract_michigan(csv_path, MI_STATES, "UTC")

    # Assert
    assert list(frame.columns) == ["fips_code", "county", "state", "customers_out", "ts"]
    assert set(frame["state"]) == {"Michigan", "MI"}
    assert set(frame["fips_code"]) <= {"26163", "26125"}
    assert frame["customers_out"].tolist() == [120.0, 95.0, 14.0]


def test_extract_michigan_customers_out_schema_respects_state_list(fixtures_dir: Path) -> None:
    # Arrange
    csv_path = fixtures_dir / "eaglei" / "new_customers_out_2018.csv"

    # Act
    frame = extract_michigan(csv_path, ["Michigan"], "UTC")

    # Assert
    assert frame["county"].tolist() == ["Wayne", "Wayne"]
    assert frame["customers_out"].tolist() == [50.0, 60.0]
    assert not frame["state"].eq("MI").any()


def test_extract_michigan_timestamps_are_utc(fixtures_dir: Path) -> None:
    # Arrange
    csv_path = fixtures_dir / "eaglei" / "new_customers_out_2018.csv"

    # Act
    frame = extract_michigan(csv_path, MI_STATES, "UTC")

    # Assert
    assert str(frame["ts"].dt.tz) == "UTC"
    assert frame["ts"].iloc[0] == pd.Timestamp("2018-01-01 00:00:00", tz="UTC")


def test_extract_michigan_converts_source_timezone_to_utc(fixtures_dir: Path) -> None:
    # Arrange
    csv_path = fixtures_dir / "eaglei" / "new_customers_out_2018.csv"

    # Act
    frame = extract_michigan(csv_path, MI_STATES, "America/Detroit")

    # Assert
    assert frame["ts"].iloc[0] == pd.Timestamp("2018-01-01 05:00:00", tz="UTC")


def test_parse_mcc_keeps_michigan_pads_fips_and_drops_total(fixtures_dir: Path) -> None:
    # Arrange
    path = fixtures_dir / "eaglei" / "MCC.csv"

    # Act
    frame = parse_mcc(path)

    # Assert
    assert frame.to_dict("list") == {"county_fips": ["26001", "26163"], "customers": [3455, 820000]}
    validate(frame, "county_customers")


def test_parse_mcc_all_states_zero_pads_every_county(fixtures_dir: Path) -> None:
    # Arrange
    path = fixtures_dir / "eaglei" / "MCC.csv"

    # Act
    frame = parse_mcc(path, state_fips="")

    # Assert
    assert frame["county_fips"].tolist() == ["01001", "26001", "26163"]
    assert all(len(code) == 5 for code in frame["county_fips"])


def test_parse_coverage_returns_michigan_by_year(fixtures_dir: Path) -> None:
    # Arrange
    path = fixtures_dir / "eaglei" / "coverage_history.csv"

    # Act
    frame = parse_coverage(path)

    # Assert
    assert frame["year"].tolist() == [2018, 2019, 2020, 2021, 2022]
    assert str(frame["year"].dtype) == "int64"
    assert frame["coverage"].tolist() == pytest.approx([0.52, 0.89, 0.94, 0.95, 0.95])


def test_parse_coverage_accepts_postal_code_and_converts_percent(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "coverage_pct.csv"
    path.write_text(
        "year,state,total_customers,min_covered,max_covered,min_pct_covered,max_pct_covered\n"
        "1/1/19,MI,100,50,60,52,60\n"
        "1/1/19,OH,100,50,60,80,90\n",
        encoding="utf-8",
    )

    # Act
    frame = parse_coverage(path, state="MI")

    # Assert
    assert frame["year"].tolist() == [2019]
    assert frame["coverage"].tolist() == pytest.approx([0.52])


@responses.activate
def test_file_table_prefers_figshare_api_names_and_sizes(cfg: Config, fixtures_dir: Path) -> None:
    # Arrange
    body = _fixture(fixtures_dir, "old_sum_2023.csv")
    _serve(cfg, {OLD_2023: body})
    session = requests.Session()

    # Act
    table = file_table(cfg, session)

    # Assert
    assert table[OLD_2023] == (TEMPLATE.format(id=44574907), len(body))
    assert len(table) == 11


@responses.activate
def test_file_table_falls_back_to_config_when_api_fails(cfg: Config) -> None:
    # Arrange
    responses.add(responses.GET, API_URL, status=500)
    session = requests.Session()

    # Act
    table = file_table(cfg, session)

    # Assert
    assert table["eaglei_outages_2019.csv"] == (TEMPLATE.format(id=42547885), None)
    assert table["MCC.csv"] == (TEMPLATE.format(id=42547708), None)
    assert len(table) == 11


@responses.activate
def test_file_table_uses_config_for_names_missing_from_api(cfg: Config) -> None:
    # Arrange
    listing = {
        "files": [
            {
                "name": "eaglei_outages_2019.csv",
                "id": 42547885,
                "size": 5,
                "download_url": "https://example.org/2019",
            }
        ]
    }
    responses.add(responses.GET, API_URL, json=listing)
    session = requests.Session()

    # Act
    table = file_table(cfg, session)

    # Assert
    assert table["eaglei_outages_2019.csv"] == ("https://example.org/2019", 5)
    assert table["eaglei_outages_2018.csv"] == (TEMPLATE.format(id=42547879), None)


@responses.activate
def test_run_extracts_each_year_and_writes_processed_tables(
    cfg: Config, fixtures_dir: Path
) -> None:
    # Arrange
    bodies = {NEW_2018: _fixture(fixtures_dir, "new_customers_out_2018.csv")}
    bodies[OLD_2023] = _fixture(fixtures_dir, "old_sum_2023.csv")
    bodies.update(_aux_bodies(fixtures_dir))
    _serve(cfg, bodies)

    # Act
    result = run(cfg, years=[2018, 2023])

    # Assert
    assert result == {"years": {2018: 3, 2023: 3}, "failed": []}
    frame = read_table(cfg.interim / "eaglei_mi_2018.parquet", "eaglei_mi")
    assert frame["fips_code"].tolist() == ["26163", "26163", "26001"]
    assert read_table(cfg.processed / "county_customers.parquet", "county_customers").shape == (
        2,
        2,
    )
    coverage = read_table(cfg.processed / "coverage.parquet", "coverage")
    assert coverage["year"].tolist() == [2018, 2019, 2020, 2021, 2022]
    assert (cfg.raw / "eaglei" / NEW_2018).exists()


@responses.activate
def test_run_skips_year_with_existing_parquet(cfg: Config, fixtures_dir: Path) -> None:
    # Arrange
    _serve(cfg, _aux_bodies(fixtures_dir))
    write_table(_mi_frame(2), cfg.interim / "eaglei_mi_2023.parquet", "eaglei_mi")

    # Act
    result = run(cfg, years=[2023])

    # Assert
    assert result == {"years": {2023: 2}, "failed": []}
    year_urls = [c.request.url for c in responses.calls if "/44574907" in c.request.url]
    assert year_urls == []


@responses.activate
def test_run_delete_raw_removes_csv_after_extract(cfg: Config, fixtures_dir: Path) -> None:
    # Arrange
    bodies = {OLD_2023: _fixture(fixtures_dir, "old_sum_2023.csv")}
    bodies.update(_aux_bodies(fixtures_dir))
    _serve(cfg, bodies)

    # Act
    result = run(cfg, years="2023", delete_raw=True)

    # Assert
    assert result == {"years": {2023: 3}, "failed": []}
    assert not (cfg.raw / "eaglei" / OLD_2023).exists()
    assert (cfg.interim / "eaglei_mi_2023.parquet").exists()


@responses.activate
def test_run_reports_failed_year_and_continues(cfg: Config, fixtures_dir: Path) -> None:
    # Arrange
    bodies = {OLD_2023: _fixture(fixtures_dir, "old_sum_2023.csv")}
    bodies.update(_aux_bodies(fixtures_dir))
    _serve(cfg, bodies)

    # Act
    result = run(cfg, years=[2019, 2023, 2030])

    # Assert
    assert result == {"years": {2023: 3}, "failed": [2019, 2030]}
    log_text = (cfg.logs_dir / "failed_downloads.tsv").read_text(encoding="utf-8")
    assert "/42547885" in log_text
    assert not (cfg.interim / "eaglei_mi_2019.parquet").exists()


@responses.activate
def test_run_without_aux_files_writes_no_processed_tables(cfg: Config, fixtures_dir: Path) -> None:
    # Arrange
    _serve(cfg, {})

    # Act
    result = run(cfg, years=[])

    # Assert
    assert result == {"years": {}, "failed": []}
    assert not (cfg.processed / "county_customers.parquet").exists()
    assert not (cfg.processed / "coverage.parquet").exists()


@responses.activate
def test_run_defaults_to_configured_years(cfg: Config, fixtures_dir: Path) -> None:
    # Arrange
    _serve(cfg, _aux_bodies(fixtures_dir))
    years = [int(y) for y in cfg.get("years.eaglei")]
    for year in years:
        write_table(_mi_frame(1), cfg.interim / f"eaglei_mi_{year}.parquet", "eaglei_mi")

    # Act
    result = run(cfg)

    # Assert
    assert result == {"years": {year: 1 for year in years}, "failed": []}


def test_parse_mcc_rejects_file_without_customer_column(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "MCC.csv"
    path.write_text("County_FIPS,Total\n26163,820000\n", encoding="utf-8")

    # Act / Assert
    with pytest.raises(ValueError, match="County_FIPS and Customers"):
        parse_mcc(path)


def test_fetch_returns_none_for_name_not_in_table(tmp_path: Path) -> None:
    # Arrange
    session = requests.Session()
    net = {"max_attempts": 1, "backoff_base": 0.0, "timeout": 5.0}

    # Act
    result = _fetch("unlisted.csv", {}, session, tmp_path, tmp_path / "failed.tsv", net)

    # Assert
    assert result is None
