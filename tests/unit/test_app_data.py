"""Offline unit tests for outage.app_data (tiny processed inputs written into the cfg tmp dirs)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from outage import app_data
from outage.config import Config
from outage.contracts import APP_FILES, APP_GEOJSON, APP_METRICS, read_table

pytestmark = pytest.mark.unit

OLD = time.time() - 3600.0  # inputs are written "an hour ago" so outputs are always newer


def ts(text: str) -> pd.Timestamp:
    """A UTC timestamp."""
    # Arrange helper
    return pd.Timestamp(text, tz="UTC")


def _age(path: Path) -> None:
    """Push a file's mtime into the past so later writes count as newer."""
    # Arrange helper
    os.utime(path, (OLD, OLD))


def _daily_grid(ids, days, id_name: str) -> pd.DataFrame:
    """One row per (id, day) for the given ids and days."""
    # Arrange helper
    return pd.MultiIndex.from_product([list(ids), days], names=[id_name, "date"]).to_frame(
        index=False
    )


def default_inputs() -> dict[str, object]:
    """Every processed, interim and models input, keyed by file name; tiny and deterministic."""
    # Arrange helper
    counties = pd.DataFrame(
        {
            "county_fips": ["26163", "26125"],
            "county": ["Wayne", "Oakland"],
            "land_area_sqmi": [614.0, 867.0],
            "pop_lat": [42.30, 42.68],
            "pop_lon": [-83.23, -83.36],
            "population": [1793561, 1274395],
        }
    )
    customers = pd.DataFrame({"county_fips": ["26163", "26125"], "customers": [410000, 370000]})
    hour_times = [ts("2024-07-15 18:00") + pd.Timedelta(hours=h) for h in range(6)]
    county_hour = pd.DataFrame(
        {
            "county_fips": ["26163"] * 6 + ["26125"] * 6 + ["26163", "26163"],
            "ts_hour": hour_times + hour_times + [ts("2018-06-01 00:00"), ts("2026-01-01 00:00")],
            "customers_out": [0.0, 10.4, 300.6, 120.0, 0.3, 0.0]
            + [0.0, 0.0, 5.0, 60.0, 80.0, 0.0]
            + [500.0, 70.0],
        }
    )
    county_hour["pct_out"] = county_hour["customers_out"] / 4000.0
    county_day_dates = pd.date_range("2024-07-14", "2024-07-17", freq="D")
    county_day = _daily_grid(["26163", "26125"], county_day_dates, "county_fips")
    county_day = pd.concat(
        [
            county_day,
            pd.DataFrame({"county_fips": ["26163"], "date": [pd.Timestamp("2018-06-01")]}),
        ],
        ignore_index=True,
    )
    county_day["y_outage_day"] = (county_day["date"] == pd.Timestamp("2024-07-15")).astype(int)
    county_day["customer_hours"] = 1000.0 * county_day["y_outage_day"] + 1.0
    county_day["singles_proxy"] = 2
    county_day["max_customers_out"] = 500.0 * county_day["y_outage_day"]
    county_day["customers"] = 1000.0
    county_day["threshold"] = 50.0
    events = pd.DataFrame(
        {
            "event_id": ["26163_2024071518", "26125_2024071519", "26099_2024082616", "26163_2018"],
            "county_fips": ["26163", "26125", "26099", "26163"],
            "start_ts": [
                ts("2024-07-15 18:00"),
                ts("2024-07-15 19:00"),
                ts("2024-08-26 16:00"),
                ts("2018-06-01 00:00"),
            ],
            "peak_ts": [
                ts("2024-07-15 20:00"),
                ts("2024-07-15 21:00"),
                ts("2024-08-26 18:00"),
                ts("2018-06-01 02:00"),
            ],
            "end_ts": [
                ts("2024-07-16 06:00"),
                ts("2024-07-16 07:00"),
                ts("2024-08-29 16:00"),
                ts("2018-06-02 00:00"),
            ],
            "peak_customers_out": [1950.0, 800.0, 900.0, 300.0],
            "customer_hours": [5000.0, 3000.0, 2000.0, 100.0],
            "tail_hours": [2.0, 1.0, 3.0, 0.0],
        }
    )
    storm_events = pd.DataFrame(
        {
            "begin_ts": [
                ts("2024-07-15 18:30"),
                ts("2024-07-15 18:45"),
                ts("2024-07-15 19:30"),
                ts("2024-07-15 19:30"),
                ts("2024-07-20 20:00"),
                ts("2024-07-20 21:00"),
                ts("2018-06-01 12:00"),
            ],
            "end_ts": [ts("2024-07-15 19:00")] * 7,
            "cz_type": ["C"] * 7,
            "cz_fips": [163, 163, 163, 125, 163, 999, 163],
            "county_fips": ["26163", "26163", "26163", "26125", None, "26999", "26163"],
            "cz_name": ["WAYNE"] * 7,
            "event_type": [
                "Thunderstorm Wind",
                "Thunderstorm Wind",
                "Tree",
                "Tree",
                "Hail",
                "Hail",
                "Hail",
            ],
            "magnitude": [60.0, 58.0, np.nan, np.nan, np.nan, np.nan, 1.0],
            "magnitude_type": ["EG"] * 7,
            "damage_property": [0.0] * 7,
        }
    )
    # One row per county, day and scenario; 26125 on 2024-07-16 has no perfect-information row.
    county_predictions = pd.DataFrame(
        {
            "county_fips": ["26163", "26163", "26125", "26125", "26163", "26125"],
            "date": pd.to_datetime(
                ["2024-07-15", "2024-07-16", "2024-07-15", "2024-07-16", "2024-07-15", "2024-07-15"]
            ),
            "scenario": ["B_day_ahead"] * 4 + ["A_perfect"] * 2,
            "split": ["test"] * 6,
            "p_outage": [0.7, 0.2, 0.4, 0.3, 0.95, 0.9],
            "customer_hours_pred": [1000.0, 10.0, 500.0, 20.0, 1.0, 1.0],
            "singles_pred": [2.0] * 6,
            "driver_1": ["fc1_gust_max_mph", "", "", "", "", ""],
            "driver_2": ["fc1_precip_in", "", "", "", "", ""],
            "driver_3": [""] * 6,
        }
    )
    circuits = pd.DataFrame(
        {
            "circuit_id": ["C001", "C002", "C003"],
            "county_fips": ["26163", "26125", "26125"],
            "lat": [42.2, 42.6, 42.7],
            "lon": [-83.3, -83.3, -82.9],
            "length_mi": [10.5, 8.0, 14.0],
            "pct_overhead": [80.0, 60.0, 90.0],
            "tree_canopy_pct": [35.0, 20.0, 45.0],
            "canopy_source": ["NLCD 2018", "synthetic", "NLCD 2018"],
            "tract_geoid": ["26163000100", "26125000200", "26125000300"],
            "n_customers": [981, 4163, 4871],
            "voltage_kv": [12.5, 4.16, 12.5],
            "has_ami": [1, 0, 1],
            "rural": [0, 1, 0],
        }
    )
    circuit_days = pd.date_range("2023-11-01", "2024-12-31", freq="D")
    circuit_day = _daily_grid(circuits["circuit_id"], circuit_days, "circuit_id")
    circuit_day["county_fips"] = circuit_day["circuit_id"].map(
        dict(zip(circuits["circuit_id"], circuits["county_fips"], strict=True))
    )
    circuit_day["has_ami"] = circuit_day["circuit_id"].map(
        dict(zip(circuits["circuit_id"], circuits["has_ami"], strict=True))
    )
    circuit_day["n_singles"] = (circuit_day["date"].dt.dayofyear % 3).astype("int32")
    circuit_day["n_hidden_singles"] = (circuit_day["n_singles"] // 2).astype("int32")
    circuit_day["y_single"] = (circuit_day["n_singles"] > 0).astype(int)
    # Condition as known at the start of each day (SYNTHETIC values; the day-of-year phase
    # varies them so the first-of-month rows are not all alike).
    phase = (circuit_day["date"].dt.dayofyear % 7).to_numpy(dtype=float)
    base_age = circuit_day["circuit_id"].map({"C001": 40.0, "C002": 22.0, "C003": 51.0})
    base_age = base_age.to_numpy(dtype=float)
    years_since = 1.0 + phase / 2.0
    circuit_day["years_since_trim"] = years_since.astype("float32")
    circuit_day["trim_overdue_yrs"] = np.maximum(years_since - 3.0, 0.0).astype("float32")
    circuit_day["veg_encroach_est"] = (0.2 + 0.1 * phase / 6.0).astype("float32")
    circuit_day["pole_age_mean"] = base_age.astype("float32")
    circuit_day["pole_age_p90"] = (base_age + 8.0).astype("float32")
    circuit_day["share_poles_over_60"] = np.clip((base_age - 40.0) / 40.0, 0.0, 1.0).astype(
        "float32"
    )
    circuit_day["transformer_age_mean"] = (0.8 * base_age).astype("float32")
    circuit_day["porcelain_cutout_share"] = (0.2 + 0.01 * phase).astype("float32")
    circuit_day["sic_arrester_share"] = np.float32(0.5)
    circuit_day["covered_conductor_share"] = np.float32(0.1)
    circuit_day["replacements_365d"] = phase.astype("int32") % 3
    ami_daily = _daily_grid(["C001", "C002", "C003"], circuit_days, "circuit_id")
    ami_daily["momentary_count"] = 1.0
    ami_daily["sag_count"] = 0.0
    ami_daily["last_gasp_restore_pairs"] = 2.0
    ami_daily["voltage_std_pu"] = np.float32(0.01)
    ami_daily["incipient_signature_count"] = 0.0
    ami_daily["pct_meters_reporting"] = 97.0
    circuit_predictions = pd.DataFrame(
        {
            "circuit_id": ["C001", "C001", "C001", "C003", "C003", "C003", "C001", "C001"],
            "date": pd.to_datetime(["2024-07-15"] * 6 + ["2025-01-02", "2023-12-01"]),
            "model": pd.Categorical(["M4", "M5", "M5_cov50", "M4", "M5", "M5_cov50", "M4", "M4"]),
            "risk": [0.2, 0.6, 0.5, 0.3, 0.7, 0.4, 0.3, 0.1],
            "driver_1": ["fc1_gust_max_mph", "fc1_gust_max_mph", "", "", "", "", "", ""],
            "driver_2": ["pole_age_yrs"] + [""] * 7,
            "driver_3": [""] * 8,
        }
    )
    waveforms = pd.DataFrame(
        {
            "snippet_id": ["normal_00"] * 4,
            "kind": ["normal"] * 4,
            "sample": [0, 1, 2, 3],
            "t_ms": np.float32([0.0, 0.1, 0.2, 0.3]),
            "voltage_pu": np.float32([0.0, 0.5, 1.0, 0.5]),
            "voltage_v": np.float32([0.0, 4.0, 8.0, 4.0]),
        }
    )
    waveform_metrics = pd.DataFrame(
        {
            "snippet_id": ["normal_00"],
            "kind": ["normal"],
            "rms_pu": [0.99],
            "sag_depth_pu": [0.0],
            "duration_ms": [0.0],
            "thd_pct": [1.2],
            "label": ["normal"],
        }
    )
    sweep_daily = pd.DataFrame(
        {
            "model": ["M4", "M5", "M4", "M5"],
            "date": pd.to_datetime(["2024-07-15", "2024-07-15", "2024-07-16", "2024-07-16"]),
            "n_swept": [5, 6, 4, 4],
            "n_work_points": [10, 12, 8, 8],
            "singles": [3.0, 3.0, 0.0, 0.0],
            "captured": [2.0, 3.0, 0.0, 0.0],
            "hidden_singles": [1.0, 1.0, 0.0, 0.0],
            "hidden_captured": [0.0, 1.0, 0.0, 0.0],
        }
    )
    coverage = pd.DataFrame({"year": [2024], "coverage": [0.97]})
    eaglei_times = [ts("2024-07-15 18:00"), ts("2024-07-15 19:00")]
    eaglei = {
        f"eaglei_mi_{year}.parquet": pd.DataFrame(
            {
                "fips_code": ["26163", "26125", "26163", "26125"],
                "county": ["Wayne", "Oakland", "Wayne", "Oakland"],
                "state": ["Michigan"] * 4,
                "customers_out": [1.0, 2.0, 3.0, 4.0],
                "ts": eaglei_times * 2,
            }
        )
        for year in (2024, 2025)
    }
    geojson = json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"county_fips": fips, "county": name, "ALAND": 1},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [lon, lat],
                                [lon + 0.2, lat],
                                [lon + 0.2, lat + 0.2],
                                [lon, lat + 0.2],
                                [lon, lat],
                            ]
                        ],
                    },
                }
                for fips, name, lon, lat in (
                    ("26163", "Wayne", -83.2312345, 42.1234567),
                    ("26125", "Oakland", -83.36, 42.68),
                )
            ],
        }
    )
    metrics = json.dumps({"m1": {"B_day_ahead": {"pr_auc": float("nan"), "n": 10}}}, allow_nan=True)
    return {
        "counties.parquet": counties,
        "county_customers.parquet": customers,
        "county_shapes.geojson": geojson,
        "county_hour.parquet": county_hour,
        "county_day.parquet": county_day,
        "events.parquet": events,
        "storm_events.parquet": storm_events,
        "county_predictions.parquet": county_predictions,
        "circuits.parquet": circuits,
        "circuit_day.parquet": circuit_day,
        "circuit_predictions.parquet": circuit_predictions,
        "ami_daily.parquet": ami_daily,
        "waveforms.parquet": waveforms,
        "waveform_metrics.parquet": waveform_metrics,
        "sweep_daily.parquet": sweep_daily,
        "coverage.parquet": coverage,
        "eaglei_mi_2024.parquet": eaglei["eaglei_mi_2024.parquet"],
        "eaglei_mi_2025.parquet": eaglei["eaglei_mi_2025.parquet"],
        "county_metrics.json": metrics,
        "circuit_metrics.json": json.dumps({"M4": {"pr_auc": 0.4}}),
        "sweep_backtest.json": json.dumps({"M4": {"coverage_share": 0.3}}),
        "tail_metrics.json": json.dumps({"tuned": {"mae": 2.0}}),
        "synthetic_calibration.json": json.dumps({"counties": {"26163": {"ratio": 1.02}}}),
    }


def _location(cfg: Config, name: str) -> Path:
    """Where an input file lives."""
    # Arrange helper
    if name.startswith("eaglei_mi_"):
        return cfg.interim / name
    if name.endswith(".json"):
        return cfg.models_dir / name
    return cfg.processed / name


def write_world(cfg: Config, skip=(), override: dict | None = None) -> None:
    """Write the default inputs (minus ``skip``, plus ``override``) and age them."""
    # Arrange helper
    inputs = default_inputs()
    inputs.update(override or {})
    for name, payload in inputs.items():
        if name in skip:
            continue
        path = _location(cfg, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(payload, pd.DataFrame):
            payload.to_parquet(path, index=False)
        else:
            path.write_text(payload, encoding="utf-8")
        _age(path)


def out(cfg: Config, name: str) -> Path:
    """Path of an app output by contract name."""
    # Arrange helper
    return cfg.app_dir / APP_FILES[name]


def test_full_run_writes_every_output_and_validates_contracts(cfg):
    # Arrange
    write_world(cfg)

    # Act
    result = app_data.run(cfg)

    # Assert
    assert "skipped" not in result
    for name, file_name in APP_FILES.items():
        read_table(cfg.app_dir / file_name, name)
    assert (cfg.app_dir / APP_GEOJSON).is_file()
    assert (cfg.app_dir / APP_METRICS).is_file()
    assert result["rows"]["county_hourly.parquet"] == 6
    assert result["rows"]["storms.parquet"] == 2
    assert result["total_mb"] == pytest.approx(sum(result["sizes_mb"].values()), abs=1e-3)


def test_app_tables_are_the_contract_set():
    # Arrange
    expected = set(APP_FILES)

    # Act
    builders = set(app_data.BUILDERS)

    # Assert
    assert builders == expected


def test_county_table_flags_dte_counties_from_settings(cfg):
    # Arrange
    write_world(cfg)
    cfg.settings["dte"] = {"counties": {"26163": {"name": "Wayne", "share": 0.8}}}

    # Act
    app_data.run(cfg)
    counties = pd.read_parquet(out(cfg, "app_counties"))

    # Assert
    by_fips = counties.set_index("county_fips")
    assert bool(by_fips.loc["26163", "in_dte"]) is True
    assert by_fips.loc["26163", "dte_share"] == pytest.approx(0.8)
    assert bool(by_fips.loc["26125", "in_dte"]) is False
    assert by_fips.loc["26125", "dte_share"] == 0.0


def test_counties_without_customers_are_left_out_with_a_warning(cfg, caplog):
    # Arrange
    extra = pd.DataFrame(
        {
            "county_fips": ["26163", "26125", "26099"],
            "county": ["Wayne", "Oakland", "Macomb"],
            "land_area_sqmi": [614.0, 867.0, 480.0],
            "pop_lat": [42.30, 42.68, 42.68],
            "pop_lon": [-83.23, -83.36, -82.92],
            "population": [1793561, 1274395, 881217],
        }
    )
    write_world(cfg, override={"counties.parquet": extra})

    # Act
    with caplog.at_level("WARNING", logger="outage.app_data"):
        app_data.run(cfg)
    counties = pd.read_parquet(out(cfg, "app_counties"))

    # Assert
    assert sorted(counties["county_fips"]) == ["26125", "26163"]
    assert "1 counties have no customer count" in caplog.text


def test_county_hourly_keeps_nonzero_rows_in_the_year_span(cfg):
    # Arrange
    write_world(cfg)

    # Act
    app_data.run(cfg)
    hourly = pd.read_parquet(out(cfg, "app_county_hourly"))

    # Assert
    assert hourly["customers_out"].dtype == np.int32
    assert (hourly["customers_out"] > 0).all()
    assert hourly["ts_hour"].dt.year.between(2019, 2025).all()
    assert sorted(hourly.loc[hourly["county_fips"] == "26163", "customers_out"]) == [10, 120, 301]


def test_county_daily_joins_predictions_and_keeps_blank_drivers(cfg):
    # Arrange
    write_world(cfg)

    # Act
    app_data.run(cfg)
    daily = pd.read_parquet(out(cfg, "app_county_daily"))

    # Assert
    assert len(daily) == 8  # 2 counties x 4 days; the 2018 row is out of span
    row = daily.loc[(daily["county_fips"] == "26163") & (daily["date"] == "2024-07-15")].iloc[0]
    assert row["p_day_ahead"] == pytest.approx(0.7, rel=1e-6)
    assert row["p_perfect"] == pytest.approx(0.95, rel=1e-6)
    assert row["customer_hours_pred"] == pytest.approx(1000.0)
    assert row["driver_1"] == "fc1_gust_max_mph"
    no_pred = daily.loc[(daily["county_fips"] == "26163") & (daily["date"] == "2024-07-14")]
    assert no_pred["p_day_ahead"].isna().all()
    blank = daily.loc[(daily["county_fips"] == "26125") & (daily["date"] == "2024-07-16")]
    assert blank["driver_1"].iloc[0] == ""
    assert blank["p_perfect"].isna().all()


def test_storm_labels_use_the_most_common_report_type_with_ties_sorted(cfg):
    # Arrange
    write_world(cfg)

    # Act
    app_data.run(cfg)
    storms = pd.read_parquet(out(cfg, "app_storms")).sort_values("start_date")

    # Assert
    # Two Thunderstorm Wind and two Tree reports tie; the alphabetical first wins.
    assert storms["label"].tolist() == [
        "Jul 15, 2024 · Thunderstorm Wind",
        "Aug 26, 2024 · Outage event",
    ]
    assert storms["event_type"].tolist()[0] == "Thunderstorm Wind"
    assert storms["event_type"].isna().tolist() == [False, True]
    assert storms["storm_id"].tolist() == ["2024-07-15", "2024-08-26"]


def test_storms_are_sorted_by_customer_hours_and_limited_to_the_span(cfg):
    # Arrange
    write_world(cfg)

    # Act
    app_data.run(cfg)
    storms = pd.read_parquet(out(cfg, "app_storms"))

    # Assert
    assert storms["customer_hours"].is_monotonic_decreasing
    assert storms["start_date"].dt.year.between(2019, 2025).all()
    assert storms["customer_hours"].tolist() == [8000.0, 2000.0]


def test_storm_reports_are_placed_inside_the_county_jitter(cfg):
    # Arrange
    write_world(cfg)

    # Act
    app_data.run(cfg)
    reports = pd.read_parquet(out(cfg, "app_storm_reports"))
    again = app_data.run(cfg, force=True)

    # Assert
    centroids = {"26163": (42.30, -83.23), "26125": (42.68, -83.36)}
    assert "26999" not in set(reports["county_fips"])
    assert reports["county_fips"].notna().all()
    assert reports["date"].dt.year.between(2019, 2025).all()
    for row in reports.itertuples():
        lat0, lon0 = centroids[row.county_fips]
        assert abs(row.lat - lat0) <= 0.05 + 1e-6
        assert abs(row.lon - lon0) <= 0.05 + 1e-6
    assert again["rows"]["storm_reports.parquet"] == len(reports)


def test_storm_reports_with_missing_county_centroid_warn(cfg, caplog):
    # Arrange
    write_world(cfg)

    # Act
    with caplog.at_level("WARNING", logger="outage.app_data"):
        app_data.run(cfg)

    # Assert
    assert "storm reports lack a county centroid" in caplog.text


def test_circuit_risk_joins_singles_and_fills_missing_days_with_zero(cfg):
    # Arrange
    write_world(cfg)

    # Act
    app_data.run(cfg)
    risk = pd.read_parquet(out(cfg, "app_circuit_risk"))

    # Assert
    assert len(risk) == 7  # 2 circuits x 3 models on 2024-07-15, plus one 2025 row
    assert set(risk["model"]) == {"M4", "M5", "M5_cov50"}
    assert risk["risk"].dtype == np.float32
    # 2024-07-15 is day 197 and 197 % 3 == 2; hidden singles are n // 2 in the fixture world.
    joined = risk.loc[(risk["circuit_id"] == "C001") & (risk["model"] == "M5")].iloc[0]
    assert joined["n_singles"] == 2
    assert joined["n_hidden_singles"] == 1
    late = risk.loc[risk["date"] == "2025-01-02"].iloc[0]
    assert late["n_singles"] == 0
    assert late["n_hidden_singles"] == 0
    assert (risk["date"] != "2023-12-01").all()


def test_ami_keeps_only_ami_circuits_from_35_days_before_the_test_span(cfg):
    # Arrange
    write_world(cfg)
    expected_days = len(pd.date_range("2023-11-27", "2024-12-31"))

    # Act
    app_data.run(cfg)
    ami = pd.read_parquet(out(cfg, "app_ami"))

    # Assert
    assert set(ami["circuit_id"]) == {"C001", "C003"}
    assert len(ami) == 2 * expected_days
    assert ami["date"].min() == pd.Timestamp("2023-11-27")
    assert ami["date"].max() == pd.Timestamp("2024-12-31")
    # 2024-01-01 is day 1 and 1 % 3 == 1: the singles join reaches the AMI rows.
    jan_first = ami.loc[(ami["circuit_id"] == "C001") & (ami["date"] == "2024-01-01")].iloc[0]
    assert jan_first["n_singles"] == 1


def test_circuits_keep_canopy_source_and_drop_the_pole_and_trim_columns(cfg):
    # Arrange
    write_world(cfg)

    # Act
    app_data.run(cfg)
    circuits = pd.read_parquet(out(cfg, "app_circuits"))

    # Assert
    assert "canopy_source" in circuits.columns
    assert circuits.set_index("circuit_id").loc["C002", "canopy_source"] == "synthetic"
    assert not {"pole_age_yrs", "years_since_trim", "tract_geoid"} & set(circuits.columns)


def test_condition_has_one_row_per_circuit_on_each_first_of_month(cfg):
    # Arrange
    write_world(cfg)

    # Act
    app_data.run(cfg)
    condition = read_table(out(cfg, "app_condition"), "app_condition")

    # Assert
    assert condition["date"].dt.day.eq(1).all()
    assert condition["date"].min() == pd.Timestamp("2024-01-01")
    assert condition["date"].max() == pd.Timestamp("2024-12-01")
    assert len(condition) == 3 * 12  # 3 circuits x 12 months in the fixture's circuit_day span
    assert condition.groupby("circuit_id").size().to_dict() == {"C001": 12, "C002": 12, "C003": 12}
    assert not condition.duplicated(["circuit_id", "date"]).any()


def test_condition_values_and_dtypes_follow_the_contract(cfg):
    # Arrange
    write_world(cfg)

    # Act
    app_data.run(cfg)
    condition = pd.read_parquet(out(cfg, "app_condition"))
    jan = condition.loc[(condition["circuit_id"] == "C001") & (condition["date"] == "2024-01-01")]

    # Assert
    assert list(condition.columns) == [
        "circuit_id",
        "date",
        "years_since_trim",
        "trim_overdue_yrs",
        "veg_encroach_est",
        "pole_age_mean",
        "pole_age_p90",
        "share_poles_over_60",
        "transformer_age_mean",
        "porcelain_cutout_share",
        "sic_arrester_share",
        "covered_conductor_share",
        "replacements_365d",
    ]
    float_cols = [
        c for c in condition.columns if c not in {"circuit_id", "date", "replacements_365d"}
    ]
    assert all(condition[c].dtype == np.float32 for c in float_cols)
    assert condition["replacements_365d"].dtype == np.int32
    # 2024-01-01 is day 1 of the year, so the fixture phase is 1 and years since trim is 1.5.
    assert jan["years_since_trim"].iloc[0] == pytest.approx(1.5)
    assert jan["trim_overdue_yrs"].iloc[0] == pytest.approx(0.0)
    assert jan["pole_age_mean"].iloc[0] == pytest.approx(40.0)
    assert jan["share_poles_over_60"].iloc[0] == pytest.approx(0.0)


def test_condition_is_an_empty_table_without_a_first_of_month_in_the_span(cfg):
    # Arrange
    days = default_inputs()["circuit_day.parquet"]
    mid_month = days.loc[days["date"].dt.day != 1].reset_index(drop=True)
    write_world(cfg, override={"circuit_day.parquet": mid_month})

    # Act
    app_data.run(cfg)

    # Assert
    condition = read_table(out(cfg, "app_condition"), "app_condition")
    assert condition.empty
    assert list(condition.columns)[:2] == ["circuit_id", "date"]


def test_sweep_and_waveforms_are_copied_per_contract(cfg):
    # Arrange
    write_world(cfg)

    # Act
    app_data.run(cfg)
    sweep = pd.read_parquet(out(cfg, "app_sweep_daily"))
    waves = pd.read_parquet(out(cfg, "app_waveforms"))

    # Assert
    assert sorted(sweep["model"].unique()) == ["M4", "M5"]
    assert sweep["n_swept"].dtype == np.int32
    assert list(waves.columns) == ["snippet_id", "kind", "t_ms", "voltage_pu"]
    assert waves["t_ms"].dtype == np.float32


def test_coverage_lists_each_eaglei_year_with_rows_and_counties(cfg):
    # Arrange
    write_world(cfg)

    # Act
    app_data.run(cfg)
    coverage = pd.read_parquet(out(cfg, "app_coverage")).set_index("year")

    # Assert
    assert list(coverage.index) == [2024, 2025]
    assert coverage.loc[2024, "coverage"] == pytest.approx(0.97)
    assert np.isnan(coverage.loc[2025, "coverage"])
    assert coverage.loc[2024, "eaglei_rows"] == 4
    assert coverage.loc[2024, "counties"] == 2


def test_county_geojson_keeps_two_properties_and_four_decimals(cfg):
    # Arrange
    write_world(cfg)

    # Act
    app_data.run(cfg)
    text = (cfg.app_dir / APP_GEOJSON).read_text(encoding="utf-8")
    geo = json.loads(text)

    # Assert
    assert ": " not in text and ", " not in text  # compact separators
    first = geo["features"][0]
    assert first["properties"] == {"county_fips": "26163", "county": "Wayne"}
    assert first["geometry"]["coordinates"][0][0] == [-83.2312, 42.1235]
    assert geo["type"] == "FeatureCollection"


def test_metrics_json_nan_becomes_null_and_summary_counts_inputs(cfg):
    # Arrange
    write_world(cfg)

    # Act
    app_data.run(cfg)
    metrics = json.loads((cfg.app_dir / APP_METRICS).read_text(encoding="utf-8"))

    # Assert
    assert metrics["county"]["m1"]["B_day_ahead"]["pr_auc"] is None
    assert metrics["circuit"] == {"M4": {"pr_auc": 0.4}}
    assert metrics["data_summary"] == {
        "counties": 2,
        "eaglei_years": [2024, 2025],
        "eaglei_rows": 8,
        "storms": 2,
        "circuits": 3,
    }
    assert metrics["built_at"].endswith("+00:00")


def test_missing_metric_files_are_null(cfg):
    # Arrange
    write_world(cfg, skip={"circuit_metrics.json"})

    # Act
    app_data.run(cfg)
    metrics = json.loads((cfg.app_dir / APP_METRICS).read_text(encoding="utf-8"))

    # Assert
    assert metrics["circuit"] is None
    assert metrics["sweep"] == {"M4": {"coverage_share": 0.3}}


def test_second_run_is_skipped_until_an_input_changes(cfg):
    # Arrange
    write_world(cfg)
    app_data.run(cfg)

    # Act
    skipped = app_data.run(cfg)
    touched = cfg.processed / "events.parquet"
    os.utime(touched, (time.time() + 60, time.time() + 60))
    rebuilt = app_data.run(cfg)

    # Assert
    assert skipped == {"skipped": True}
    assert "skipped" not in rebuilt


def test_force_rebuilds_even_when_up_to_date(cfg):
    # Arrange
    write_world(cfg)
    app_data.run(cfg)

    # Act
    result = app_data.run(cfg, force=True)

    # Assert
    assert "skipped" not in result


def test_a_missing_output_forces_a_rebuild(cfg):
    # Arrange
    write_world(cfg)
    app_data.run(cfg)
    out(cfg, "app_sweep_daily").unlink()

    # Act
    result = app_data.run(cfg)

    # Assert
    assert "skipped" not in result
    assert out(cfg, "app_sweep_daily").is_file()


@pytest.mark.parametrize("required", app_data.REQUIRED)
def test_missing_required_input_names_the_cli_step(cfg, required):
    # Arrange
    write_world(cfg, skip={required})
    step = app_data.STEP_FOR[required]

    # Act / Assert
    with pytest.raises(FileNotFoundError, match=f"run {step} first"):
        app_data.run(cfg)


@pytest.mark.parametrize(
    ("skipped", "absent"),
    [
        ("storm_events.parquet", ["storm_reports.parquet"]),
        ("circuits.parquet", ["circuits.parquet"]),
        ("circuit_predictions.parquet", ["circuit_risk.parquet"]),
        ("circuit_day.parquet", ["condition.parquet", "circuit_risk.parquet", "ami.parquet"]),
        ("ami_daily.parquet", ["ami.parquet"]),
        ("waveforms.parquet", ["waveforms.parquet"]),
        ("waveform_metrics.parquet", ["waveform_metrics.parquet"]),
        ("sweep_daily.parquet", ["sweep_daily.parquet"]),
    ],
)
def test_missing_optional_input_leaves_out_only_its_outputs(cfg, skipped, absent):
    # Arrange
    write_world(cfg, skip={skipped})

    # Act
    app_data.run(cfg)

    # Assert
    for file_name in APP_FILES.values():
        assert (cfg.app_dir / file_name).is_file() == (file_name not in absent), file_name
    assert (cfg.app_dir / APP_GEOJSON).is_file()
    assert (cfg.app_dir / APP_METRICS).is_file()


def test_missing_storm_events_gives_outage_event_labels_and_null_type(cfg):
    # Arrange
    write_world(cfg, skip={"storm_events.parquet"})

    # Act
    app_data.run(cfg)
    storms = pd.read_parquet(out(cfg, "app_storms"))

    # Assert
    assert storms["label"].str.endswith("· Outage event").all()
    assert storms["event_type"].isna().all()


def test_missing_county_predictions_keep_the_columns_empty(cfg):
    # Arrange
    write_world(cfg, skip={"county_predictions.parquet"})

    # Act
    app_data.run(cfg)
    daily = pd.read_parquet(out(cfg, "app_county_daily"))

    # Assert
    assert len(daily) == 8
    assert daily["p_day_ahead"].isna().all()
    assert daily["p_perfect"].isna().all()
    assert daily["split"].isna().all()
    assert daily["customer_hours"].dtype == np.float32


def test_missing_circuits_drop_the_circuit_count_from_the_summary(cfg):
    # Arrange
    write_world(cfg, skip={"circuits.parquet"})

    # Act
    app_data.run(cfg)
    metrics = json.loads((cfg.app_dir / APP_METRICS).read_text(encoding="utf-8"))

    # Assert
    assert metrics["data_summary"]["circuits"] is None


def test_missing_coverage_file_gives_nan_coverage(cfg):
    # Arrange
    write_world(cfg, skip={"coverage.parquet"})

    # Act
    app_data.run(cfg)
    coverage = pd.read_parquet(out(cfg, "app_coverage"))

    # Assert
    assert coverage["coverage"].isna().all()
    assert len(coverage) == 2


def test_no_eaglei_interim_files_gives_an_empty_coverage_table(cfg, caplog):
    # Arrange
    write_world(cfg, skip={"eaglei_mi_2024.parquet", "eaglei_mi_2025.parquet"})

    # Act
    with caplog.at_level("WARNING", logger="outage.app_data"):
        app_data.run(cfg)
    coverage = pd.read_parquet(out(cfg, "app_coverage"))
    metrics = json.loads((cfg.app_dir / APP_METRICS).read_text(encoding="utf-8"))

    # Assert
    assert coverage.empty
    assert list(coverage.columns) == ["year", "coverage", "eaglei_rows", "counties"]
    assert metrics["data_summary"]["eaglei_years"] is None
    assert "no EAGLE-I interim file for 2024" in caplog.text


def test_storms_outside_the_span_give_an_empty_storm_table(cfg):
    # Arrange
    events = pd.DataFrame(
        {
            "event_id": ["26163_2018"],
            "county_fips": ["26163"],
            "start_ts": [ts("2018-06-01 00:00")],
            "peak_ts": [ts("2018-06-01 02:00")],
            "end_ts": [ts("2018-06-02 00:00")],
            "peak_customers_out": [300.0],
            "customer_hours": [100.0],
            "tail_hours": [0.0],
        }
    )
    write_world(cfg, override={"events.parquet": events})

    # Act
    app_data.run(cfg)
    storms = pd.read_parquet(out(cfg, "app_storms"))

    # Assert
    read_table(out(cfg, "app_storms"), "app_storms")
    assert storms.empty
    assert list(storms.columns) == [
        "storm_id",
        "label",
        "start_date",
        "end_date",
        "start_ts",
        "end_ts",
        "peak_customers_out",
        "customer_hours",
        "event_type",
    ]


def test_county_hourly_with_no_rows_in_span_is_an_empty_table(cfg):
    # Arrange
    hour = pd.DataFrame(
        {
            "county_fips": ["26163"],
            "ts_hour": [ts("2018-06-01 00:00")],
            "customers_out": [500.0],
            "pct_out": [1.0],
        }
    )
    write_world(cfg, override={"county_hour.parquet": hour})

    # Act
    app_data.run(cfg)

    # Assert
    read_table(out(cfg, "app_county_hourly"), "app_county_hourly")
    assert pd.read_parquet(out(cfg, "app_county_hourly")).empty


def test_storm_reports_empty_when_every_report_is_excluded(cfg):
    # Arrange
    reports = default_inputs()["storm_events.parquet"]
    excluded = reports.loc[reports["county_fips"].isna() | (reports["begin_ts"].dt.year < 2019)]
    write_world(cfg, override={"storm_events.parquet": excluded.reset_index(drop=True)})

    # Act
    app_data.run(cfg)

    # Assert
    read_table(out(cfg, "app_storm_reports"), "app_storm_reports")
    assert pd.read_parquet(out(cfg, "app_storm_reports")).empty


def test_unique_ids_suffix_repeated_base_dates():
    # Arrange
    bases = pd.Series(["2024-07-15", "2024-07-15", "2024-07-15", "2024-08-01"])

    # Act
    ids = app_data._unique_ids(bases)

    # Assert
    assert ids == ["2024-07-15", "2024-07-15_2", "2024-07-15_3", "2024-08-01"]


def test_storm_event_type_is_none_without_reports_or_inside_window():
    # Arrange
    reports = pd.DataFrame(
        {"date": pd.to_datetime(["2024-07-15", "2024-07-16"]), "event_type": ["Tree", "Hail"]}
    )
    start, end = pd.Timestamp("2024-08-01"), pd.Timestamp("2024-08-02")

    # Act
    no_file = app_data._storm_event_type(None, start, end)
    no_reports = app_data._storm_event_type(reports, start, end)

    # Assert
    assert no_file is None
    assert no_reports is None


def test_naive_day_drops_timezone_and_keeps_local_day():
    # Arrange
    aware = pd.Series(pd.to_datetime(["2024-07-15 23:30"]).tz_localize("America/Detroit"))
    naive = pd.Series(pd.to_datetime(["2024-07-15 12:00"]))

    # Act
    from_aware = app_data._naive_day(aware)
    from_naive = app_data._naive_day(naive)

    # Assert
    assert from_aware.iloc[0] == pd.Timestamp("2024-07-15")
    assert from_aware.dt.tz is None
    assert from_naive.iloc[0] == pd.Timestamp("2024-07-15")


def test_round_coords_handles_empty_and_nested_arrays():
    # Arrange
    empty: list = []
    ring = [[[-83.23456, 42.12346], [-83.0, 42.0]]]

    # Act
    rounded_empty = app_data._round_coords(empty)
    rounded_ring = app_data._round_coords(ring)

    # Assert
    assert rounded_empty == []
    assert rounded_ring == [[[-83.2346, 42.1235], [-83.0, 42.0]]]


def test_json_safe_turns_numpy_and_non_finite_values_into_plain_json():
    # Arrange
    node = {
        "a": np.float64("nan"),
        "b": [np.int64(3), float("inf"), 1.5, np.float32(2.5)],
        "c": {"d": True, "e": None},
    }

    # Act
    safe = app_data._json_safe(node)

    # Assert
    assert safe == {"a": None, "b": [3, None, 1.5, 2.5], "c": {"d": True, "e": None}}
    assert isinstance(safe["b"][0], int)


def test_empty_frame_has_the_contract_columns_and_dtypes():
    # Arrange
    name = "app_county_hourly"

    # Act
    empty = app_data._empty(name)

    # Assert
    assert list(empty.columns) == ["county_fips", "ts_hour", "customers_out"]
    assert str(empty["ts_hour"].dtype) == "datetime64[ns, UTC]"
    assert empty.empty


def test_is_fresh_is_false_while_any_output_is_missing(tmp_path):
    # Arrange
    present = tmp_path / "a.parquet"
    present.write_text("x", encoding="utf-8")
    missing = tmp_path / "b.parquet"

    # Act
    fresh = app_data._is_fresh([present, missing], [present])

    # Assert
    assert fresh is False


def test_run_returns_row_counts_keyed_by_file_name(cfg):
    # Arrange
    write_world(cfg)

    # Act
    result = app_data.run(cfg)

    # Assert
    assert result["rows"]["storms.parquet"] == 2
    assert result["rows"]["county_daily.parquet"] == 8
    assert set(result["sizes_mb"]) >= {"counties.parquet", "counties.geojson", "metrics.json"}


def test_year_span_comes_from_training_and_test_years(cfg):
    # Arrange
    cfg.settings["years"] = {"train": [2020, 2021], "test": [2024, 2025]}

    # Act
    span = app_data._year_span(cfg)
    test_span = app_data._test_span(cfg)

    # Assert
    assert span == (2020, 2025)
    assert test_span == (pd.Timestamp("2024-01-01"), pd.Timestamp("2026-01-01"))


def test_local_day_converts_utc_to_the_local_calendar_date():
    # Arrange
    utc = pd.Series(pd.to_datetime(["2024-07-16 02:30"]).tz_localize("UTC"))

    # Act
    local = app_data._local_day(utc, "America/Detroit")

    # Assert
    assert local.iloc[0] == pd.Timestamp("2024-07-15")


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (
            {"models": {"M4": {"pr_auc": 0.4}}, "ami_uplift": {"pr_auc_delta": 0.1}},
            {"M4": {"pr_auc": 0.4}, "ami_uplift": {"pr_auc_delta": 0.1}},
        ),
        ({"M4": {"pr_auc": 0.4}}, {"M4": {"pr_auc": 0.4}}),
        (None, None),
    ],
)
def test_flatten_circuit_metrics_lifts_models_block(given, expected) -> None:
    # Arrange
    payload = given
    # Act
    out = app_data.flatten_circuit_metrics(payload)
    # Assert
    assert out == expected


def test_rephrase_drivers_rewrites_fallbacks_and_drops_repeats() -> None:
    # Arrange
    frame = pd.DataFrame(
        {
            "driver_1": ["doy_sin = 0.5", "52 mph gusts forecast", None],
            "driver_2": ["doy_cos = -0.2", "leaf_on = 0", "customers = 3.42e+03"],
            "driver_3": ["unknown_x = 4", "", ""],
        }
    )
    # Act
    out = app_data.rephrase_drivers(frame)
    # Assert
    assert out.iloc[0].tolist() == ["time of year", "unknown_x = 4", ""]
    assert out.iloc[1].tolist() == ["52 mph gusts forecast", "", ""]
    assert out.iloc[2].tolist() == ["3,420 customers in the county", "", ""]


def test_rephrase_drivers_leaves_frames_without_drivers_alone() -> None:
    # Arrange
    frame = pd.DataFrame({"risk": [0.1]})
    # Act
    out = app_data.rephrase_drivers(frame)
    # Assert
    assert out is frame
