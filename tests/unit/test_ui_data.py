"""Offline unit tests for outage.ui.data (loaders and joins over the committed fixture world)."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from outage.config import REPO_ROOT
from outage.contracts import APP_FILES, APP_GEOJSON, APP_METRICS, CONTRACTS, read_table
from outage.ui import data as ui

pytestmark = pytest.mark.unit

STORM_ONE = ("2024-07-15 18:00", "2024-07-17 18:00")  # 48 hours, three counties
STORM_TWO = ("2024-08-26 16:00", "2024-08-28 16:00")  # 48 hours, Oakland unaffected
STORM_DAY = "2024-07-15"


@pytest.fixture(autouse=True)
def _fresh_cache():
    """Streamlit caches are process-wide; clear them around every test."""
    # Arrange
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, fixtures_dir: Path) -> Path:
    """Point the loaders at the committed fixture world."""
    # Arrange
    folder = fixtures_dir / "app"
    monkeypatch.setenv(ui.APP_DIR_ENV, str(folder))
    return folder


@pytest.fixture
def empty_world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the loaders at an empty folder, so every table reads as empty."""
    # Arrange
    monkeypatch.setenv(ui.APP_DIR_ENV, str(tmp_path))
    return tmp_path


def test_app_dir_defaults_to_the_repo_data_folder(monkeypatch):
    # Arrange
    monkeypatch.delenv(ui.APP_DIR_ENV, raising=False)

    # Act
    folder = ui.app_dir()

    # Assert
    assert folder == REPO_ROOT / "data" / "app"


def test_app_dir_follows_the_environment_variable(monkeypatch, tmp_path):
    # Arrange
    monkeypatch.setenv(ui.APP_DIR_ENV, str(tmp_path))

    # Act
    folder = ui.app_dir()

    # Assert
    assert folder == tmp_path


def test_app_dir_ignores_an_empty_environment_variable(monkeypatch):
    # Arrange
    monkeypatch.setenv(ui.APP_DIR_ENV, "")

    # Act
    folder = ui.app_dir()

    # Assert
    assert folder == REPO_ROOT / "data" / "app"


@pytest.mark.parametrize("name", list(APP_FILES))
def test_load_table_reads_every_fixture_table_with_its_contract_columns(world, name):
    # Arrange
    expected = [c.name for c in CONTRACTS[name]]

    # Act
    frame = ui.load_table(name)

    # Assert
    assert list(frame.columns) == expected
    assert len(frame) > 0


@pytest.mark.parametrize("name", list(APP_FILES))
def test_load_table_returns_empty_frames_with_contract_dtypes_when_missing(empty_world, name):
    # Arrange
    expected = [c.name for c in CONTRACTS[name]]

    # Act
    frame = ui.load_table(name)

    # Assert
    assert frame.empty
    assert list(frame.columns) == expected


def test_load_table_cache_is_keyed_by_folder(fixtures_dir, tmp_path, monkeypatch):
    # Arrange
    monkeypatch.setenv(ui.APP_DIR_ENV, str(fixtures_dir / "app"))
    first = ui.load_table("app_counties")

    # Act
    monkeypatch.setenv(ui.APP_DIR_ENV, str(tmp_path))
    second = ui.load_table("app_counties")
    monkeypatch.setenv(ui.APP_DIR_ENV, str(fixtures_dir / "app"))
    third = ui.load_table("app_counties")

    # Assert
    assert len(first) == 3
    assert second.empty
    assert len(third) == 3


def test_load_table_reloads_when_the_file_is_rewritten(empty_world, fixtures_dir):
    # Arrange
    source = fixtures_dir / "app" / APP_FILES["app_counties"]
    target = empty_world / APP_FILES["app_counties"]
    shutil.copy(source, target)
    before = ui.load_table("app_counties")
    rewritten = before.iloc[:1].copy()
    rewritten.to_parquet(target, index=False)
    later = time.time() + 30
    os.utime(target, (later, later))

    # Act
    after = ui.load_table("app_counties")

    # Assert
    assert len(before) == 3
    assert len(after) == 1


def test_load_metrics_and_geojson_read_the_fixture(world):
    # Arrange
    expected_keys = {"county", "circuit", "sweep", "tail", "synthetic_calibration"}

    # Act
    metrics = ui.load_metrics()
    geojson = ui.load_geojson()

    # Assert
    assert expected_keys <= set(metrics)
    assert metrics["data_summary"]["counties"] == 3
    assert metrics["county"]["m1"]["B_day_ahead"]["reliability_bins"]
    assert geojson["type"] == "FeatureCollection"
    assert [f["properties"]["county_fips"] for f in geojson["features"]] == [
        "26163",
        "26125",
        "26099",
    ]


def test_load_metrics_and_geojson_fall_back_when_missing(empty_world):
    # Arrange
    expected_geojson = {"type": "FeatureCollection", "features": []}

    # Act
    metrics = ui.load_metrics()
    geojson = ui.load_geojson()

    # Assert
    assert metrics == {}
    assert geojson == expected_geojson


def test_has_data_needs_both_county_tables(world, empty_world):
    # Arrange
    source = world / APP_FILES["app_counties"]
    shutil.copy(source, empty_world / APP_FILES["app_counties"])

    # Act
    only_counties = ui.has_data()
    shutil.copy(world / APP_FILES["app_county_daily"], empty_world / APP_FILES["app_county_daily"])
    both = ui.has_data()

    # Assert
    assert only_counties is False
    assert both is True


def test_has_data_is_false_for_an_empty_folder(empty_world):
    # Arrange
    expected = False

    # Act
    result = ui.has_data()

    # Assert
    assert result is expected


def test_county_names_map_fips_to_names(world):
    # Arrange
    expected = {"26163": "Wayne", "26125": "Oakland", "26099": "Macomb"}

    # Act
    names = ui.county_names()

    # Assert
    assert names == expected


def test_storm_hourly_is_dense_for_every_county_and_hour(world):
    # Arrange
    start, end = STORM_ONE

    # Act
    grid = ui.storm_hourly(start, end)

    # Assert
    assert len(grid) == 3 * 48
    assert grid.groupby("county_fips").size().to_dict() == {"26099": 48, "26125": 48, "26163": 48}
    assert grid["ts_local"].iloc[0] == "2024-07-15 14:00"
    wayne_first = grid.loc[grid["county_fips"] == "26163"].iloc[0]
    assert wayne_first["customers_out"] == pytest.approx(102.0)
    assert wayne_first["pct_out"] == pytest.approx(102.0 / 410000 * 100)


def test_storm_hourly_shows_zeros_for_unaffected_counties(world):
    # Arrange
    start, end = STORM_TWO

    # Act
    grid = ui.storm_hourly(start, end)
    totals = grid.groupby("county_fips")["customers_out"].sum()

    # Assert
    assert totals["26125"] == 0.0
    assert totals["26163"] > 0
    assert grid.loc[grid["county_fips"] == "26125", "pct_out"].eq(0.0).all()


def test_storm_hourly_caps_the_window_at_max_hours(world):
    # Arrange
    start, end = "2024-07-15 18:00", "2024-08-30 16:00"  # about 1,000 hours

    # Act
    grid = ui.storm_hourly(start, end)

    # Assert
    assert len(grid) == 3 * ui.DEFAULT_MAX_HOURS
    assert grid["ts_hour"].min() == pd.Timestamp("2024-07-15 18:00", tz="UTC")
    assert grid["ts_hour"].max() == pd.Timestamp("2024-07-15 18:00", tz="UTC") + pd.Timedelta(
        hours=ui.DEFAULT_MAX_HOURS - 1
    )


def test_storm_hourly_takes_naive_times_as_utc_and_matches_aware_times(world):
    # Arrange
    naive = ("2024-07-15 18:00", "2024-07-15 20:00")
    aware = (
        pd.Timestamp("2024-07-15 18:00", tz="UTC"),
        pd.Timestamp("2024-07-15 20:00", tz="UTC"),
    )

    # Act
    from_naive = ui.storm_hourly(*naive)
    from_aware = ui.storm_hourly(*aware)

    # Assert
    pd.testing.assert_frame_equal(from_naive, from_aware)


def test_storm_hourly_is_empty_for_a_reversed_window(world):
    # Arrange
    start, end = "2024-07-17 18:00", "2024-07-15 18:00"

    # Act
    grid = ui.storm_hourly(start, end)

    # Assert
    assert grid.empty
    assert list(grid.columns) == ["county_fips", "ts_hour", "ts_local", "customers_out", "pct_out"]


def test_storm_hourly_is_all_zero_without_hourly_outages(monkeypatch, tmp_path, world):
    # Arrange
    shutil.copy(world / APP_FILES["app_counties"], tmp_path / APP_FILES["app_counties"])
    monkeypatch.setenv(ui.APP_DIR_ENV, str(tmp_path))

    # Act
    grid = ui.storm_hourly(*STORM_ONE)

    # Assert
    assert len(grid) == 3 * 48
    assert (grid["customers_out"] == 0).all()
    assert (grid["pct_out"] == 0).all()


def test_storm_hourly_with_no_counties_is_empty(empty_world):
    # Arrange
    start, end = STORM_ONE

    # Act
    grid = ui.storm_hourly(start, end)

    # Assert
    assert grid.empty


def test_statewide_hourly_sums_the_counties_and_keeps_zero_hours(world):
    # Arrange
    start, end = STORM_ONE
    by_county = ui.storm_hourly(start, end)

    # Act
    statewide = ui.statewide_hourly(start, end)

    # Assert
    assert len(statewide) == 48
    expected = by_county.groupby("ts_hour")["customers_out"].sum().to_numpy()
    assert np.allclose(statewide["customers_out"].to_numpy(), expected)
    assert statewide["ts_local"].iloc[0] == "2024-07-15 14:00"


def test_statewide_hourly_is_zero_when_no_outages_are_in_the_window(world):
    # Arrange
    start, end = "2024-01-01 00:00", "2024-01-02 00:00"

    # Act
    statewide = ui.statewide_hourly(start, end)

    # Assert
    assert len(statewide) == 24
    assert (statewide["customers_out"] == 0).all()


def test_statewide_hourly_without_hourly_table_is_zero(empty_world):
    # Arrange
    start, end = STORM_ONE

    # Act
    statewide = ui.statewide_hourly(start, end)

    # Assert
    assert len(statewide) == 48
    assert (statewide["customers_out"] == 0).all()


def test_day_predictions_join_county_names_for_the_date(world):
    # Arrange
    expected_counties = {"Wayne", "Oakland", "Macomb"}

    # Act
    rows = ui.day_predictions(STORM_DAY)

    # Assert
    assert len(rows) == 3
    assert set(rows["county"]) == expected_counties
    assert list(rows.columns[:3]) == ["county_fips", "county", "date"]
    assert rows["p_perfect"].notna().all()


def test_day_predictions_accept_a_tz_aware_timestamp_for_the_local_day(world):
    # Arrange
    local_noon = pd.Timestamp("2024-07-15 12:00", tz="America/Detroit")

    # Act
    rows = ui.day_predictions(local_noon)

    # Assert
    assert len(rows) == 3
    assert (rows["date"] == pd.Timestamp("2024-07-15")).all()


def test_day_predictions_are_empty_for_a_day_without_rows(world):
    # Arrange
    day = "2023-01-01"

    # Act
    rows = ui.day_predictions(day)

    # Assert
    assert rows.empty
    assert "county" in rows.columns


def test_circuit_day_joins_the_risk_of_one_model_for_the_day(world):
    # Arrange
    expected_rows = len(ui.load_table("app_circuits"))

    # Act
    m4 = ui.circuit_day(STORM_DAY, "M4")

    # Assert
    assert len(m4) == expected_rows == 20
    assert m4["risk"].notna().all()


def test_circuit_day_shows_m5_risk_that_differs_from_m4_on_storm_days(world):
    # Arrange
    m4 = ui.circuit_day(STORM_DAY, "M4").set_index("circuit_id")
    m5 = ui.circuit_day(STORM_DAY, "M5").set_index("circuit_id")

    # Act
    changed = (m4["risk"] - m5["risk"]).abs()

    # Assert
    assert (changed > 0).all()


def test_circuit_day_keeps_circuits_without_a_risk_row(world):
    # Arrange
    day = "2023-01-01"

    # Act
    rows = ui.circuit_day(day, "M4")

    # Assert
    assert len(rows) == 20
    assert rows["risk"].isna().all()
    assert "n_singles" in rows.columns


def test_circuit_day_rejects_an_unknown_model(world):
    # Arrange
    model = "M9"

    # Act / Assert
    with pytest.raises(ValueError, match="unknown circuit model"):
        ui.circuit_day(STORM_DAY, model)


def test_circuit_day_accepts_a_tz_aware_date(world):
    # Arrange
    local = pd.Timestamp("2024-07-15 09:00", tz="America/Detroit")

    # Act
    rows = ui.circuit_day(local, "M5_cov50")

    # Assert
    assert len(rows) == 20
    assert rows["risk"].notna().any()


def test_ami_window_returns_the_days_that_end_on_the_end_date(world):
    # Arrange
    circuit = "C001"
    end = "2024-07-20"

    # Act
    window = ui.ami_window(circuit, end)

    # Assert
    assert len(window) == 30
    assert window["date"].is_monotonic_increasing
    assert window["date"].iloc[0] == pd.Timestamp("2024-06-21")
    assert window["date"].iloc[-1] == pd.Timestamp(end)
    assert set(window["circuit_id"]) == {circuit}


def test_ami_window_takes_a_custom_length(world):
    # Arrange
    circuit = "C002"

    # Act
    window = ui.ami_window(circuit, "2024-07-20", days=7)

    # Assert
    assert len(window) == 7
    assert window["date"].iloc[0] == pd.Timestamp("2024-07-14")


def test_ami_window_accepts_a_tz_aware_end_date(world):
    # Arrange
    end = pd.Timestamp("2024-07-20 23:00", tz="America/Detroit")

    # Act
    window = ui.ami_window("C001", end, days=30)

    # Assert
    assert len(window) == 30
    assert window["date"].iloc[-1] == pd.Timestamp("2024-07-20")


def test_ami_window_is_empty_for_a_circuit_without_ami(world):
    # Arrange
    circuit = "C011"

    # Act
    window = ui.ami_window(circuit, "2024-07-20")

    # Assert
    assert window.empty


def test_fixture_world_passes_every_contract_and_json_shape(fixtures_dir):
    # Arrange
    folder = fixtures_dir / "app"

    # Act
    tables = {name: read_table(folder / file_name, name) for name, file_name in APP_FILES.items()}
    geojson = json.loads((folder / APP_GEOJSON).read_text(encoding="utf-8"))
    metrics = json.loads((folder / APP_METRICS).read_text(encoding="utf-8"))

    # Assert
    assert len(tables) == len(APP_FILES)
    assert geojson["type"] == "FeatureCollection"
    assert set(metrics) >= {"county", "circuit", "sweep", "tail", "synthetic_calibration"}
    assert metrics["circuit"]["ami_uplift"]["pr_auc_delta"] > 0


# ---------------------------------------------------------------------------
# condition_asof and ami_alerts
# ---------------------------------------------------------------------------


@pytest.fixture
def small_world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A tiny hand-made app folder: three circuits, two monthly condition snapshots, AMI rows."""
    # Arrange
    circuits = pd.DataFrame(
        {
            "circuit_id": ["C1", "C2", "C3"],
            "county_fips": ["26163"] * 3,
            "lat": [42.0, 42.1, 42.2],
            "lon": [-83.0, -83.1, -83.2],
            "n_customers": [100, 200, 300],
            "length_mi": [5.0, 6.0, 7.0],
            "pct_overhead": [80.0, 70.0, 60.0],
            "tree_canopy_pct": [0.10, 0.20, 0.30],
            "canopy_source": "NLCD 2021",
            "has_ami": [1, 1, 0],
        }
    )
    snaps = {"circuit_id": ["C1", "C1", "C2"], "date": ["2024-06-01", "2024-07-01", "2024-07-01"]}
    condition = pd.DataFrame(snaps).assign(
        date=lambda d: pd.to_datetime(d["date"]),
        years_since_trim=[4.0, 4.1, 2.0],
        trim_overdue_yrs=[1.0, 1.1, 0.0],
        veg_encroach_est=[0.3, 0.31, 0.1],
        pole_age_mean=[40.0, 40.0, np.nan],
        pole_age_p90=[50.0, 50.0, np.nan],
        share_poles_over_60=[0.2, 0.2, np.nan],
        transformer_age_mean=[30.0, 30.0, np.nan],
        porcelain_cutout_share=[0.3, 0.3, np.nan],
        sic_arrester_share=[0.1, 0.1, np.nan],
        covered_conductor_share=[0.1, 0.1, np.nan],
        replacements_365d=[1, 1, 0],
    )
    # D = 2024-07-10, so the window (7 days, lag 2) is Jul 2 to Jul 8 inclusive.
    rows = []
    for circuit, day, sags, sigs in [
        ("C1", "2024-07-03", 2, 3),  # three signatures in the window: high
        ("C1", "2024-07-09", 9, 9),  # after D-2 (Jul 8): must not count
        ("C2", "2024-07-03", 1, 1),  # one signature: medium
        ("C2", "2024-06-30", 5, 5),  # before the window: must not count
    ]:
        rows.append((circuit, pd.Timestamp(day), 0.0, float(sags), 0.0, 0.01, float(sigs), 0))
    ami = pd.DataFrame(
        rows,
        columns=[
            "circuit_id",
            "date",
            "momentary_count",
            "sag_count",
            "last_gasp_restore_pairs",
            "voltage_std_pu",
            "incipient_signature_count",
            "n_singles",
        ],
    )
    circuits.to_parquet(tmp_path / APP_FILES["app_circuits"], index=False)
    condition.to_parquet(tmp_path / APP_FILES["app_condition"], index=False)
    ami.to_parquet(tmp_path / APP_FILES["app_ami"], index=False)
    monkeypatch.setenv(ui.APP_DIR_ENV, str(tmp_path))
    return tmp_path


def test_condition_asof_takes_each_circuits_latest_snapshot_on_or_before_the_date(small_world):
    # Arrange
    day = "2024-07-15"

    # Act
    out = ui.condition_asof(day).set_index("circuit_id")

    # Assert
    assert list(out.index) == ["C1", "C2", "C3"]
    assert out.loc["C1", "condition_date"] == pd.Timestamp("2024-07-01")
    assert out.loc["C1", "trim_overdue_yrs"] == pytest.approx(1.1)
    assert out.loc["C2", "years_since_trim"] == 2.0
    assert np.isnan(out.loc["C3", "trim_overdue_yrs"])  # no snapshot at all
    assert pd.isna(out.loc["C3", "condition_date"])
    assert out.loc["C1", "n_customers"] == 100  # circuit columns come along


def test_condition_asof_uses_the_snapshot_dated_exactly_on_the_day_and_not_a_later_one(small_world):
    # Arrange
    on_first = "2024-06-01"
    in_between = pd.Timestamp("2024-06-20 15:00", tz="America/Detroit")

    # Act
    first = ui.condition_asof(on_first).set_index("circuit_id")
    between = ui.condition_asof(in_between).set_index("circuit_id")

    # Assert
    assert first.loc["C1", "condition_date"] == pd.Timestamp("2024-06-01")
    assert first.loc["C1", "trim_overdue_yrs"] == pytest.approx(1.0)
    assert between.loc["C1", "trim_overdue_yrs"] == pytest.approx(1.0)
    assert between["trim_overdue_yrs"].drop("C1").isna().all()  # C2 starts in July


def test_condition_asof_is_nan_for_every_circuit_before_the_first_snapshot(small_world):
    # Arrange
    day = "2024-05-31"

    # Act
    out = ui.condition_asof(day)

    # Assert
    assert len(out) == 3
    assert out["trim_overdue_yrs"].isna().all()
    assert out["condition_date"].isna().all()


def test_condition_asof_on_the_fixture_world_has_one_row_per_circuit(world):
    # Arrange
    day = "2024-07-10"

    # Act
    out = ui.condition_asof(day)

    # Assert
    assert len(out) == len(ui.load_table("app_circuits"))
    assert out["condition_date"].max() == pd.Timestamp("2024-07-01")
    assert out["trim_overdue_yrs"].notna().all()


def test_ami_alerts_read_a_window_that_ends_two_days_before_the_forecast_day(small_world):
    # Arrange
    day = "2024-07-10"

    # Act
    alerts = ui.ami_alerts(day).set_index("circuit_id")

    # Assert: the Jul 9 row (after D-2) and the Jun 30 row (before the window) are ignored
    assert alerts.loc["C1", "signatures"] == 3
    assert alerts.loc["C1", "sags"] == 2
    assert alerts.loc["C2", "signatures"] == 1
    assert alerts.loc["C2", "sags"] == 1
    assert (alerts["window_end"] == pd.Timestamp("2024-07-08")).all()


def test_ami_alerts_rank_high_before_medium_and_follow_the_thresholds(small_world):
    # Arrange
    day = "2024-07-10"

    # Act
    default = ui.ami_alerts(day)
    stricter = ui.ami_alerts(day, high_signatures=4, medium_signatures=2)
    wide = ui.ami_alerts(day, window_days=14)

    # Assert
    assert list(default["circuit_id"]) == ["C1", "C2"]
    assert list(default["severity"]) == ["high", "medium"]
    assert list(stricter["circuit_id"]) == ["C1"]  # C2 has 1 signature; C1 has 3 -> medium
    assert list(stricter["severity"]) == ["medium"]
    assert wide.loc[wide["circuit_id"] == "C2", "signatures"].iloc[0] == 6  # Jun 30 joins


def test_ami_alerts_flag_a_sag_heavy_circuit_without_any_signature(small_world):
    # Arrange: C1 and C2 have no signatures in this window, but C2 has far more sags
    ami = ui.load_table("app_ami").copy()
    ami["incipient_signature_count"] = 0.0
    ami.loc[(ami["circuit_id"] == "C2") & (ami["date"] == "2024-07-03"), "sag_count"] = 8.0
    ami.to_parquet(ui.app_dir() / APP_FILES["app_ami"], index=False)

    # Act
    alerts = ui.ami_alerts("2024-07-10", sag_quantile=0.5)

    # Assert
    assert list(alerts["circuit_id"]) == ["C2"]
    assert list(alerts["severity"]) == ["medium"]


def test_ami_alerts_are_empty_without_meter_rows_in_the_window(small_world, empty_world):
    # Arrange: the window for this day holds no rows at all
    far_future = "2025-03-01"

    # Act
    alerts = ui.ami_alerts(far_future)

    # Assert
    assert alerts.empty
    assert {"severity", "window_end", "circuit_id"} <= set(alerts.columns)


def test_ami_alerts_are_empty_when_no_circuit_crosses_a_threshold(small_world):
    # Arrange
    quiet = ui.load_table("app_ami").copy()
    quiet["incipient_signature_count"] = 0.0
    quiet["sag_count"] = 0.0
    quiet.to_parquet(ui.app_dir() / APP_FILES["app_ami"], index=False)

    # Act
    alerts = ui.ami_alerts("2024-07-10")

    # Assert
    assert alerts.empty
    assert list(alerts.columns)[:1] == ["circuit_id"]


def test_ami_alerts_on_a_missing_ami_table_are_empty(empty_world):
    # Arrange
    day = "2024-07-10"

    # Act
    alerts = ui.ami_alerts(day)

    # Assert
    assert alerts.empty
