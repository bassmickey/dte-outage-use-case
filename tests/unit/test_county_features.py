"""Unit tests for the county-day feature table, registry and leakage rules (offline)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from outage.config import DEFAULT_SETTINGS, Config, load_config
from outage.contracts import write_table
from outage.features import county_features as cf

pytestmark = pytest.mark.unit

COUNTIES = ["26001", "26003"]
OBS_DAYS = pd.date_range("2024-03-01", "2024-03-30", freq="D")
TARGET_DAYS = [pd.Timestamp("2023-12-30"), pd.Timestamp("2023-12-31"), *OBS_DAYS]
FC_LAST_RUN_DAY = pd.Timestamp("2024-03-24")


def _county_stations() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "county_fips": ["26001", "26001", "26003", "26003"],
            "station": ["AAA", "BBB", "BBB", "CCC"],
            "icao": ["KAAA", "KBBB", "KBBB", "KCCC"],
            "distance_km": [10.0, 30.0, 12.0, 12.0],
            "weight": [0.75, 0.25, 0.5, 0.5],
        }
    )


def _obs_hourly() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    hours = pd.date_range("2024-03-01 05:00", "2024-03-31 04:00", freq="h", tz="UTC")
    frames = []
    for station in ["AAA", "BBB", "CCC"]:
        n = len(hours)
        frame = pd.DataFrame(
            {
                "station": station,
                "valid_time": hours,
                "gust_max_mph": np.where(rng.random(n) < 0.3, rng.uniform(10, 50, n), np.nan),
                "wind_mean_mph": rng.uniform(0, 15, n),
                "precip_in": np.where(rng.random(n) < 0.2, rng.uniform(0, 0.3, n), 0.0),
                "fzra": (rng.random(n) < 0.01).astype("int64"),
                "ice_accretion_in": np.nan,
                "temp_f": rng.uniform(20, 50, n),
                "dewpoint_f": 20.0,
                "snowdepth_in": 0.0,
            }
        )
        frames.append(frame)
    obs = pd.concat(frames, ignore_index=True)
    # CCC is down for one local day
    down = (obs["station"] == "CCC") & (
        obs["valid_time"].dt.tz_convert("America/Detroit").dt.day == 20
    )
    return obs[~down].reset_index(drop=True)


def _forecast_hourly() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    frames = []
    for icao in ["KAAA", "KBBB", "KCCC"]:
        runs = [
            pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=h)
            for day in pd.date_range("2024-02-25", FC_LAST_RUN_DAY)
            for h in (1, 7, 13, 19)
        ]
        for run in runs:
            valid = run + pd.to_timedelta(5 + 3 * np.arange(23), unit="h")
            n = len(valid)
            late = run.hour == 19  # a run issued after the 13Z cutoff: must never be used
            q06 = np.where(valid.hour % 6 == 0, rng.uniform(0, 0.4, n), np.nan)
            frames.append(
                pd.DataFrame(
                    {
                        "station": icao,
                        "run_time": run,
                        "valid_time": valid,
                        "lead_hours": 5.0 + 3 * np.arange(23),
                        "forecast_source": "NBS",
                        "tmp_f": rng.uniform(20, 50, n),
                        "wsp_mph": rng.uniform(0, 15, n),
                        "gst_mph": 999.0 if late else rng.uniform(10, 45, n),
                        "q06_in": q06,
                        "t03": rng.uniform(0, 30, n),
                        "t06": np.nan,
                        "pzr": rng.uniform(0, 10, n),
                        "snow_in": np.where(valid.hour % 6 == 0, 0.0, np.nan),
                        "ice_in": np.where(valid.hour % 6 == 0, 0.0, np.nan),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def _county_day() -> pd.DataFrame:
    rows = []
    for fips in COUNTIES:
        for day in TARGET_DAYS:
            rows.append(
                {
                    "county_fips": fips,
                    "date": day,
                    "y_outage_day": int(day.day % 3 == 0),
                    "customer_hours": float(day.day),
                    "singles_proxy": float(day.day % 5),
                    "max_customers_out": 10.0,
                    "customers": 1000.0 if fips == "26001" else 4000.0,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def inputs(cfg: Config) -> Config:
    """Write tiny versions of every input table into ``cfg.processed``."""
    p = cfg.processed
    _obs_hourly().to_parquet(p / "obs_hourly.parquet")
    _forecast_hourly().to_parquet(p / "forecast_hourly.parquet")
    _county_stations().to_parquet(p / "county_stations.parquet")
    _county_day().to_parquet(p / "county_day.parquet")
    pd.DataFrame({"county_fips": COUNTIES, "land_area_sqmi": [500.0, 250.0]}).to_parquet(
        p / "counties.parquet"
    )
    pd.DataFrame({"year": [2024], "coverage": [0.95]}).to_parquet(p / "coverage.parquet")
    return cfg


# ----------------------------------------------------------------------------- registry


def test_feature_lists_never_contain_targets_filters_dates_or_ids():
    # Arrange
    forbidden = {*cf.TARGETS, *cf.FLAG_COLUMNS, "county_fips", "date", "issue_run"}

    # Act
    lists = {v: cf.feature_columns(v) for v in cf.VERSIONS}
    lists["base"] = cf.base_feature_columns()

    # Assert
    for name, columns in lists.items():
        assert not forbidden & set(columns), name
        assert len(columns) == len(set(columns)), name
        assert not any("forecast_source" in c or "n_stations" in c for c in columns), name


def test_feature_columns_by_version_have_expected_weather_and_shared_blocks():
    # Arrange
    shared = [*cf.ANTECEDENT, *cf.SEASON, *cf.STATIC, *cf.HISTORY]

    # Act
    obs, fc1, fc2 = (cf.feature_columns(v) for v in ("obs", "fc1", "fc2"))

    # Assert
    assert obs[-len(shared) :] == shared
    assert "obs_fzra_hrs" in obs
    assert "obs_ice_accretion_in" in obs
    assert "fc1_pzr_max" in fc1
    assert "fc2_thunder_max" in fc2
    assert not any(c.startswith("fc") for c in obs)
    assert not any(c.startswith("obs_gust") for c in fc1)
    assert len(fc1) == len(fc2)
    assert "fc1_gust_max_mph" in fc1
    assert "obs_precip_3d_in" in fc1


def test_feature_columns_rejects_unknown_version():
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="unknown feature version"):
        cf.feature_columns("fc3")
    with pytest.raises(ValueError, match="unknown feature version"):
        cf.as_base(pd.DataFrame(), "fc3")


def test_as_base_renames_base_weather_only_and_enables_scenario_d():
    # Arrange
    df = pd.DataFrame(
        {
            **{f"obs_{n}": 1.0 for n in cf.BASE_WEATHER},
            **{f"fc1_{n}": 2.0 for n in cf.BASE_WEATHER},
            "obs_fzra_hrs": 3.0,
            "fc1_pzr_max": 4.0,
            "doy_sin": 0.5,
        },
        index=[0],
    )

    # Act
    as_obs = cf.as_base(df, "obs")
    as_fc1 = cf.as_base(df, "fc1")

    # Assert
    for name in cf.BASE_WEATHER:
        assert as_obs[f"w_{name}"].iloc[0] == 1.0
        assert as_fc1[f"w_{name}"].iloc[0] == 2.0
    assert "obs_fzra_hrs" in as_obs.columns
    assert "fc1_pzr_max" in as_fc1.columns
    assert "obs_gust_max_mph" not in as_obs.columns
    assert "obs_gust_max_mph" in as_fc1.columns
    assert set(cf.base_feature_columns()) & {"w_gust_max_mph", "doy_sin"} == {
        "w_gust_max_mph",
        "doy_sin",
    }
    assert not any(c.startswith(("obs_fzra", "fc1_pzr")) for c in cf.base_feature_columns())


# ----------------------------------------------------------------------------- leakage


def _county_day_series(values: dict[str, tuple[int, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "county_fips": "26001",
            "date": pd.to_datetime(list(values)),
            "y_outage_day": [v[0] for v in values.values()],
            "singles_proxy": [v[1] for v in values.values()],
        }
    )


def test_history_windows_end_two_days_before_the_target_day():
    # Arrange: outages on 03-01 (D-9 of 03-10) and 03-08 (D-2); singles 5 on 03-08
    days = {f"2024-03-{d:02d}": (0, 0.0) for d in range(1, 21)}
    days["2024-03-01"] = (1, 1.0)
    days["2024-03-08"] = (1, 5.0)

    # Act
    out = cf.history_features(_county_day_series(days), [7, 365]).set_index("date")

    # Assert: D = 03-10 -> 7-day window 03-02..03-08 (03-01 excluded), 365-day includes both
    row = out.loc[pd.Timestamp("2024-03-10")]
    assert row["outage_days_7d"] == 1
    assert row["singles_proxy_7d"] == 5.0
    assert row["outage_days_365d"] == 2
    assert row["singles_proxy_365d"] == 6.0
    assert out.loc[pd.Timestamp("2024-03-11"), "outage_days_7d"] == 1
    assert out.loc[pd.Timestamp("2024-03-16"), "outage_days_7d"] == 1  # 03-08 still inside
    assert out.loc[pd.Timestamp("2024-03-17"), "outage_days_7d"] == 0  # 03-08 drops out


def test_history_for_day_d_does_not_use_d_minus_1_or_d():
    # Arrange: the only outage happens on D-1 and D
    days = {f"2024-03-{d:02d}": (0, 0.0) for d in range(1, 12)}
    days["2024-03-09"] = (1, 9.0)  # D-1
    days["2024-03-10"] = (1, 10.0)  # D
    frame = _county_day_series(days)
    frame.loc[frame["date"] == pd.Timestamp("2024-03-01"), ["y_outage_day", "singles_proxy"]] = [
        np.nan,
        np.nan,
    ]

    # Act
    out = cf.history_features(frame, [7, 365]).set_index("date")

    # Assert
    row = out.loc[pd.Timestamp("2024-03-10")]
    assert row["outage_days_7d"] == 0
    assert row["outage_days_365d"] == 0
    assert row["singles_proxy_7d"] == 0
    assert row["singles_proxy_365d"] == 0
    assert out.loc[pd.Timestamp("2024-03-09"), "outage_days_7d"] == 0
    assert out.loc[pd.Timestamp("2024-03-11"), "outage_days_7d"] == 1  # D-2 of 03-11 is 03-09


def test_history_is_nan_when_only_the_previous_day_has_data():
    # Arrange: a single record on D-1 and nothing before it
    frame = _county_day_series({"2024-03-09": (1, 3.0), "2024-03-10": (1, 3.0)})
    frame = frame.assign(y_outage_day=[np.nan, np.nan], singles_proxy=[np.nan, np.nan])

    # Act
    out = cf.history_features(frame, [7]).set_index("date")

    # Assert
    assert (
        out.loc[pd.Timestamp("2024-03-10"), "outage_days_7d"]
        != out.loc[pd.Timestamp("2024-03-10"), "outage_days_7d"]
    )  # NaN


# ----------------------------------------------------------------------------- run()


def test_run_writes_both_outputs_with_every_feature_column(inputs: Config):
    # Arrange
    cfg = inputs

    # Act
    result = cf.run(cfg)

    # Assert
    feats = pd.read_parquet(cfg.processed / "county_features.parquet")
    hourly = pd.read_parquet(cfg.processed / "obs_county_hourly.parquet")
    assert result["rows"] == len(feats) == len(COUNTIES) * len(TARGET_DAYS)
    assert 0.0 < result["has_fc1"] < 1.0
    assert 0.0 < result["has_obs"] < 1.0
    for version in cf.VERSIONS:
        assert set(cf.feature_columns(version)) <= set(feats.columns)
    assert set(cf.TARGETS) <= set(feats.columns)
    assert list(hourly.columns) == [
        "county_fips",
        "valid_time",
        "gust_max_mph",
        "precip_in",
        "fzra",
    ]
    assert isinstance(hourly["valid_time"].dtype, pd.DatetimeTZDtype)
    assert hourly["fzra"].between(0, 1).all()
    assert set(hourly["county_fips"]) == set(COUNTIES)


def test_run_flags_coverage_and_static_features(inputs: Config):
    # Arrange
    cfg = inputs

    # Act
    cf.run(cfg)

    # Assert
    feats = pd.read_parquet(cfg.processed / "county_features.parquet")
    dec = feats[feats["date"] < pd.Timestamp("2024-01-01")]
    mar = feats[feats["date"] >= pd.Timestamp("2024-03-01")]
    assert not dec["has_obs"].any()
    assert dec["coverage"].isna().all()
    assert (mar["coverage"] == 0.95).all()
    assert mar["has_obs"].all()
    assert mar["has_fc1"].sum() < len(mar)
    assert mar[mar["date"] <= pd.Timestamp("2024-03-22")]["has_fc1"].all()
    a = feats[feats["county_fips"] == "26001"].iloc[0]
    assert a["land_area_sqmi"] == 500.0
    assert a["customers_per_sqmi"] == pytest.approx(2.0)
    day = feats[(feats["county_fips"] == "26001") & (feats["date"] == pd.Timestamp("2024-03-07"))]
    assert day["leaf_on"].iloc[0] == 0
    assert day["doy_sin"].iloc[0] == pytest.approx(np.sin(2 * np.pi * 67 / 365.25))
    may = pd.Series(pd.to_datetime(["2024-05-01"]))
    assert cf._season(may, [5, 6])["leaf_on"].iloc[0] == 1


def test_run_forecast_features_never_use_runs_after_the_cutoff(inputs: Config):
    # Arrange: every 19Z run carries gust 999. Where the 13Z run of D-1 (D-2) exists it must be
    # chosen; only at the very end of the data does a fallback to the last 19Z run (issued before
    # the cutoff, so legitimate) appear.
    cfg = inputs

    # Act
    cf.run(cfg)

    # Assert
    feats = pd.read_parquet(cfg.processed / "county_features.parquet")
    full_fc1 = feats["date"] <= FC_LAST_RUN_DAY + pd.Timedelta(days=1)
    full_fc2 = feats["date"] <= FC_LAST_RUN_DAY + pd.Timedelta(days=2)
    assert feats.loc[full_fc1, "fc1_gust_max_mph"].max() < 100
    assert feats.loc[full_fc2, "fc2_gust_max_mph"].max() < 100
    assert feats.loc[full_fc1, "fc1_gust_max_mph"].notna().sum() > 40
    assert (feats.loc[feats["has_fc1"], "fc1_forecast_source"] == "NBS").all()
    assert feats.loc[feats["has_fc1"], "fc1_gust40_hrs"].between(0, 24).all()


def _local_daily_precip(station: str) -> pd.Series:
    obs = _obs_hourly()
    obs = obs[obs["station"] == station]
    day = obs["valid_time"].dt.tz_convert("America/Detroit").dt.tz_localize(None).dt.normalize()
    return obs.groupby(day)["precip_in"].sum()


def test_run_antecedent_and_history_use_only_days_up_to_d_minus_2(inputs: Config):
    # Arrange
    cfg = inputs
    d = pd.Timestamp("2024-03-12")
    first, last = d - pd.Timedelta(days=4), d - pd.Timedelta(days=2)
    expected_precip = (
        0.75 * _local_daily_precip("AAA").loc[first:last].sum()
        + 0.25 * _local_daily_precip("BBB").loc[first:last].sum()
    )
    history = _county_day().query("county_fips == '26001' and '2024-03-04' <= date <= '2024-03-11'")
    history = history[history["date"] <= d - pd.Timedelta(days=2)]

    # Act
    cf.run(cfg)

    # Assert
    feats = pd.read_parquet(cfg.processed / "county_features.parquet")
    row = feats[(feats["county_fips"] == "26001") & (feats["date"] == d)].iloc[0]
    assert row["obs_precip_3d_in"] == pytest.approx(expected_precip)
    assert row["outage_days_7d"] == history["y_outage_day"].sum()  # 03-04..03-10
    assert row["singles_proxy_7d"] == history["singles_proxy"].sum()
    assert len(history) == 7


def test_run_skips_when_outputs_are_newer_than_inputs(inputs: Config):
    # Arrange
    cfg = inputs
    first = cf.run(cfg)
    out = cfg.processed / "county_features.parquet"
    before = out.stat().st_mtime_ns

    # Act
    second = cf.run(cfg)

    # Assert
    assert second == first
    assert out.stat().st_mtime_ns == before


def test_run_rebuilds_when_an_input_is_newer_or_forced(inputs: Config):
    # Arrange
    cfg = inputs
    cf.run(cfg)
    out = cfg.processed / "county_features.parquet"
    stale = out.stat().st_mtime - 100
    os.utime(out, (stale, stale))

    # Act
    cf.run(cfg)
    rebuilt = out.stat().st_mtime
    os.utime(out, (stale, stale))
    forced = cf.run(cfg, force=True)

    # Assert
    assert rebuilt > stale
    assert out.stat().st_mtime > stale
    assert forced["rows"] == len(COUNTIES) * len(TARGET_DAYS)


@pytest.mark.parametrize(
    ("name", "step"),
    [
        ("obs_hourly.parquet", "download-weather"),
        ("forecast_hourly.parquet", "download-weather"),
        ("county_stations.parquet", "download-weather"),
        ("county_day.parquet", "build-targets"),
        ("counties.parquet", "download-census"),
        ("coverage.parquet", "download-eaglei"),
    ],
)
def test_run_names_the_cli_step_for_a_missing_input(inputs: Config, name: str, step: str):
    # Arrange
    (inputs.processed / name).unlink()

    # Act / Assert
    with pytest.raises(FileNotFoundError, match=step):
        cf.run(inputs)


def test_run_rejects_thresholds_the_registry_does_not_know(inputs: Config, tmp_path: Path):
    # Arrange: same data folders, different gust thresholds
    odd = load_config(
        DEFAULT_SETTINGS,
        overrides={
            "paths": {"root": str(tmp_path)},
            "nbm": {"sleep_s": 0.0},
            "features": {"gust_thresholds_mph": [45, 55]},
        },
    )

    # Act / Assert
    with pytest.raises(ValueError, match="registry"):
        cf.run(odd)


def test_county_features_table_satisfies_the_county_day_contract(inputs: Config):
    # Arrange
    cf.run(inputs)

    # Act
    feats = pd.read_parquet(inputs.processed / "county_features.parquet")
    path = write_table(feats, inputs.processed / "copy.parquet", "county_day")

    # Assert
    assert path.is_file()
    assert feats["date"].dtype.kind == "M"
