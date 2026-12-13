"""Offline unit tests for outage.targets.county_targets (tiny synthetic EAGLE-I inputs)."""

from __future__ import annotations

import os
import time
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from outage.contracts import read_table, validate, write_table
from outage.targets import county_targets as ct

pytestmark = pytest.mark.unit

DETROIT = ZoneInfo("America/Detroit")
CAPACITY_2026 = {"26163": 20000.0, "26161": 20000.0, "26115": 5000.0, "26099": 5000.0}
SCENARIO_2026 = [
    ("26163", "2026-01-05 10:00", 120),
    ("26163", "2026-01-05 11:00", 40),
    ("26163", "2026-01-05 11:15", 45),
    ("26161", "2026-01-05 10:00", 99),
    ("26115", "2026-01-05 10:00", 50),
    ("26099", "2026-01-05 10:00", 49),
]


def eaglei(rows):
    """Interim-style EAGLE-I rows from (fips, "YYYY-MM-DD HH:MM" UTC, customers_out)."""
    # Arrange helper
    return pd.DataFrame(
        {
            "fips_code": [r[0] for r in rows],
            "county": "County",
            "state": "MI",
            "customers_out": [float(r[2]) for r in rows],
            "ts": pd.DatetimeIndex(pd.to_datetime([r[1] for r in rows])).tz_localize("UTC"),
        }
    )


def customers_table(capacity: dict[str, float]) -> pd.DataFrame:
    """county_customers-style table from a {fips: customers} mapping."""
    # Arrange helper
    return pd.DataFrame(
        {"county_fips": list(capacity), "customers": [float(v) for v in capacity.values()]}
    )


def values_for(clean: pd.DataFrame, fips: str) -> list[float]:
    """Cleaned values of one county, in time order."""
    part = clean[clean["county_fips"] == fips].sort_values("ts")
    return part["customers_out"].tolist()


def write_inputs(cfg, rows_by_year, capacity):
    """Write interim EAGLE-I year files and the processed county_customers table."""
    # Arrange helper
    for year, rows in rows_by_year.items():
        write_table(eaglei(rows), cfg.interim / f"eaglei_mi_{year}.parquet", "eaglei_mi")
    write_table(
        customers_table(capacity), cfg.processed / "county_customers.parquet", "county_customers"
    )


def test_clean_absent_intervals_are_zero_and_gaps_over_thirty_minutes_stay_zero():
    # Arrange
    rows = [("26163", "2026-01-05 00:00", 5), ("26163", "2026-01-05 01:00", 7)]
    customers = customers_table({"26163": 1000.0})
    # Act
    clean = ct.clean_15min(eaglei(rows), customers, ffill_max_minutes=30)
    # Assert
    assert values_for(clean, "26163") == [5, 0, 0, 0, 7]


def test_clean_forward_fills_gaps_of_up_to_two_missing_intervals_between_non_zero_values():
    # Arrange
    rows = [
        ("26163", "2026-01-05 00:00", 100),
        ("26163", "2026-01-05 00:30", 60),
        ("26163", "2026-01-05 01:00", 50),
        ("26163", "2026-01-05 01:45", 40),
    ]
    customers = customers_table({"26163": 1000.0})
    # Act
    clean = ct.clean_15min(eaglei(rows), customers, ffill_max_minutes=30)
    # Assert
    assert values_for(clean, "26163") == [100, 100, 60, 60, 50, 50, 50, 40]


def test_clean_treats_impossible_values_as_missing():
    # Arrange
    rows = [
        ("26163", "2026-01-05 00:00", 100),
        ("26163", "2026-01-05 00:15", 1500),  # above the county's 1000 customers
        ("26163", "2026-01-05 00:30", 100),
        ("26163", "2026-01-05 00:45", -3),  # negative
        ("26163", "2026-01-05 01:00", 100),
    ]
    customers = customers_table({"26163": 1000.0})
    # Act
    clean = ct.clean_15min(eaglei(rows), customers, ffill_max_minutes=30)
    # Assert
    assert values_for(clean, "26163") == [100, 100, 100, 100, 100]


def test_clean_keeps_only_known_counties_and_fills_counties_without_rows_with_zeros():
    # Arrange
    rows = [
        ("26163", "2026-01-05 00:00", 10),
        ("26163", "2026-01-05 00:15", 10),
        ("99999", "2026-01-05 00:00", 3),
    ]
    customers = customers_table({"26163": 1000.0, "26115": 500.0})
    # Act
    clean = ct.clean_15min(eaglei(rows), customers, ffill_max_minutes=30)
    # Assert
    assert set(clean["county_fips"]) == {"26115", "26163"}
    assert values_for(clean, "26115") == [0.0, 0.0]


def test_clean_rejects_empty_input():
    # Arrange
    empty = eaglei([])
    customers = customers_table({"26163": 1000.0})
    # Act / Assert
    with pytest.raises(ValueError, match="no EAGLE-I rows"):
        ct.clean_15min(empty, customers, ffill_max_minutes=30)


def test_county_hour_takes_hourly_max_and_pct_out():
    # Arrange
    rows = [
        ("26163", "2026-01-05 10:00", 100),
        ("26163", "2026-01-05 10:15", 300),
        ("26163", "2026-01-05 10:30", 200),
        ("26163", "2026-01-05 10:45", 50),
        ("26163", "2026-01-05 11:00", 40),
    ]
    customers = customers_table({"26163": 1000.0})
    clean = ct.clean_15min(eaglei(rows), customers, ffill_max_minutes=30)
    # Act
    hourly = ct.county_hour(clean, customers)
    # Assert
    validate(hourly, "county_hour")
    by_hour = hourly.set_index("ts_hour")
    ten = pd.Timestamp("2026-01-05 10:00", tz="UTC")
    eleven = pd.Timestamp("2026-01-05 11:00", tz="UTC")
    assert by_hour.loc[ten, "customers_out"] == 300
    assert by_hour.loc[ten, "pct_out"] == pytest.approx(0.3)
    assert by_hour.loc[eleven, "customers_out"] == 40


def test_singles_proxy_counts_steps_between_one_and_twenty_five():
    # Arrange: deltas are NaN, +3, +30, -5, +1
    index = pd.date_range("2026-01-05 12:00", periods=5, freq="15min", tz="UTC")
    series = pd.Series([0.0, 3.0, 33.0, 28.0, 29.0], index=index)
    # Act
    counts = ct.singles_proxy(series, 1, 25, DETROIT)
    # Assert
    assert len(counts) == 1
    assert counts.loc[pd.Timestamp("2026-01-05")] == 2


def test_singles_proxy_uses_local_day_across_spring_forward():
    # Arrange: Detroit switches to EDT at 07:00 UTC on 2026-03-08; 05:00 UTC is local midnight EST
    index = pd.to_datetime(["2026-03-08 04:30", "2026-03-08 04:45", "2026-03-08 05:00"])
    series = pd.Series([0.0, 5.0, 6.0], index=index.tz_localize("UTC"))
    # Act
    counts = ct.singles_proxy(series, 1, 25, DETROIT)
    # Assert
    assert counts.loc[pd.Timestamp("2026-03-07")] == 1
    assert counts.loc[pd.Timestamp("2026-03-08")] == 1


def test_singles_proxy_assigns_summer_steps_to_detroit_day_not_utc_day():
    # Arrange: 03:45 UTC is 23:45 EDT on June 30; 04:00 UTC is local midnight on July 1
    index = pd.date_range("2026-07-01 03:30", periods=4, freq="15min", tz="UTC")
    series = pd.Series([0.0, 4.0, 13.0, 13.0], index=index)
    # Act
    counts = ct.singles_proxy(series, 1, 25, DETROIT)
    # Assert
    assert counts.loc[pd.Timestamp("2026-06-30")] == 1
    assert counts.loc[pd.Timestamp("2026-07-01")] == 1


def test_singles_proxy_moves_midnight_utc_into_previous_detroit_day():
    # Arrange: 00:15 UTC on July 1 is 20:15 EDT on June 30, so the step belongs to June 30
    index = pd.date_range("2026-07-01 00:00", periods=2, freq="15min", tz="UTC")
    series = pd.Series([0.0, 4.0], index=index)
    # Act
    counts = ct.singles_proxy(series, 1, 25, DETROIT)
    # Assert
    assert list(counts.index) == [pd.Timestamp("2026-06-30")]
    assert counts.iloc[0] == 1


def test_outage_threshold_is_the_larger_of_fifty_and_half_a_percent(cfg):
    # Arrange
    customers = customers_table({"big": 20000.0, "small": 5000.0, "tiny": 100.0})
    # Act
    thresholds = ct.outage_thresholds(customers, cfg)
    # Assert
    assert thresholds.to_dict() == {"big": 100.0, "small": 50.0, "tiny": 50.0}


def test_run_labels_outage_days_and_builds_customer_hours_and_singles(cfg):
    # Arrange
    write_inputs(cfg, {2026: SCENARIO_2026}, CAPACITY_2026)
    # Act
    summary = ct.run(cfg)
    # Assert
    assert summary == {"county_days": 4 * 365, "outage_days": 2, "years": [2026]}
    days = read_table(cfg.processed / "county_day.parquet", "county_day").set_index(
        ["county_fips", "date"]
    )
    jan5 = pd.Timestamp("2026-01-05")
    big = days.loc[("26163", jan5)]
    assert big["y_outage_day"] == 1  # 120 >= max(50, 100)
    assert big["max_customers_out"] == 120
    assert big["threshold"] == 100
    assert big["customer_hours"] == 165  # hour 10:00 max 120 + hour 11:00 max 45
    assert big["singles_proxy"] == 1  # the +5 step at 11:15
    assert days.loc[("26161", jan5), "y_outage_day"] == 0  # 99 < 100
    assert days.loc[("26115", jan5), "y_outage_day"] == 1  # 50 >= max(50, 25)
    assert days.loc[("26115", jan5), "threshold"] == 50
    assert days.loc[("26099", jan5), "y_outage_day"] == 0  # 49 < 50
    quiet = days.loc[("26163", pd.Timestamp("2026-01-06"))]
    assert [quiet["y_outage_day"], quiet["customer_hours"], quiet["singles_proxy"]] == [0, 0, 0]


def test_run_covers_every_local_date_of_each_covered_year(cfg):
    # Arrange
    rows_by_year = {
        2025: [("26163", "2025-06-01 12:00", 60)],
        2026: [("26163", "2026-01-05 10:00", 120)],
    }
    write_inputs(cfg, rows_by_year, {"26163": 20000.0})
    # Act
    summary = ct.run(cfg)
    # Assert
    assert summary == {"county_days": 730, "outage_days": 1, "years": [2025, 2026]}


def test_run_skips_rebuild_when_outputs_are_newer_than_inputs(cfg, monkeypatch):
    # Arrange
    write_inputs(cfg, {2026: SCENARIO_2026}, CAPACITY_2026)
    first = ct.run(cfg)
    calls: list[str] = []
    original = ct.write_table

    def spy(*args, **kwargs):
        calls.append(str(args[1]))
        return original(*args, **kwargs)

    monkeypatch.setattr(ct, "write_table", spy)
    # Act
    second = ct.run(cfg)
    # Assert
    assert second == first
    assert calls == []


def test_run_rebuilds_when_an_input_is_newer_than_the_outputs(cfg, monkeypatch):
    # Arrange
    write_inputs(cfg, {2026: SCENARIO_2026}, CAPACITY_2026)
    ct.run(cfg)
    calls: list[str] = []
    original = ct.write_table

    def spy(*args, **kwargs):
        calls.append(str(args[1]))
        return original(*args, **kwargs)

    monkeypatch.setattr(ct, "write_table", spy)
    later = time.time() + 120
    os.utime(cfg.interim / "eaglei_mi_2026.parquet", (later, later))
    # Act
    summary = ct.run(cfg)
    # Assert
    assert summary["county_days"] == 4 * 365
    assert len(calls) == 2


def test_counties_filter_limits_outputs_and_a_full_run_afterwards_rebuilds(cfg):
    # Arrange
    write_inputs(cfg, {2026: SCENARIO_2026}, CAPACITY_2026)
    ct.run(cfg)
    # Act
    subset = ct.run(cfg, counties=["26163"])
    hourly = read_table(cfg.processed / "county_hour.parquet", "county_hour")
    full = ct.run(cfg)
    # Assert
    assert subset["county_days"] == 365
    assert set(hourly["county_fips"]) == {"26163"}
    assert full["county_days"] == 4 * 365


def test_run_raises_with_download_hint_when_eaglei_files_are_missing(cfg):
    # Arrange
    write_table(
        customers_table(CAPACITY_2026),
        cfg.processed / "county_customers.parquet",
        "county_customers",
    )
    # Act / Assert
    with pytest.raises(FileNotFoundError, match="download-eaglei"):
        ct.run(cfg)


def test_run_raises_with_download_hint_when_customers_table_is_missing(cfg):
    # Arrange
    write_table(eaglei(SCENARIO_2026), cfg.interim / "eaglei_mi_2026.parquet", "eaglei_mi")
    # Act / Assert
    with pytest.raises(FileNotFoundError, match="download-eaglei"):
        ct.run(cfg)
