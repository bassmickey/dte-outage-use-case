"""Unit tests for station and county weather aggregation (hand-made frames, offline)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from outage.features import weather_features as wf
from outage.ingest import nbm

pytestmark = pytest.mark.unit

TZ = "America/Detroit"
D = pd.Timestamp("2024-07-10")


def _obs(times, station="AAA", **cols) -> pd.DataFrame:
    """Hourly obs rows; every missing column is NaN (fzra 0)."""
    n = len(times)
    frame = pd.DataFrame(
        {
            "station": station,
            "valid_time": pd.DatetimeIndex(times),
            "gust_max_mph": np.nan,
            "wind_mean_mph": np.nan,
            "precip_in": np.nan,
            "fzra": 0,
            "ice_accretion_in": np.nan,
            "temp_f": np.nan,
            "dewpoint_f": np.nan,
            "snowdepth_in": np.nan,
        },
        index=range(n),
    )
    for name, values in cols.items():
        frame[name] = values
    return frame


def _local_day_hours(day: str) -> pd.DatetimeIndex:
    """Every UTC hour belonging to one local Detroit day (23, 24 or 25 of them)."""
    start = pd.Timestamp(day).tz_localize(TZ).tz_convert("UTC")
    end = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
    return pd.date_range(start, end, freq="h", inclusive="left")


# ----------------------------------------------------------------------------- observations


def test_obs_gust_thresholds_count_hours_at_or_above():
    # Arrange
    times = pd.date_range("2024-07-10 06:00", periods=6, freq="h", tz="UTC")
    obs = _obs(times, gust_max_mph=[39.9, 40.0, 45.0, 50.0, 55.0, np.nan], wind_mean_mph=10.0)

    # Act
    out = wf.obs_station_daily(obs, TZ, gust_thresholds=(40, 50))

    # Assert
    row = out.iloc[0]
    assert row["gust_max_mph"] == 55.0
    assert row["gust40_hrs"] == 4
    assert row["gust50_hrs"] == 2
    assert row["wind_max_mph"] == 10.0
    assert row["obs_hours"] == 6


def test_obs_gust_falls_back_to_mean_wind_when_no_gust_reported():
    # Arrange
    times = pd.date_range("2024-07-10 06:00", periods=3, freq="h", tz="UTC")
    obs = _obs(times, gust_max_mph=[np.nan, np.nan, 20.0], wind_mean_mph=[8.0, 41.0, 5.0])

    # Act
    out = wf.obs_station_daily(obs, TZ)

    # Assert
    row = out.iloc[0]
    assert row["gust_max_mph"] == 41.0
    assert row["gust40_hrs"] == 1
    assert row["gust50_hrs"] == 0


def test_obs_precip_sum_and_max_rolling_six_hours():
    # Arrange: the busiest 6-hour window (hours 2..7) holds 0.3+0.1+0.4+0.2 = 1.0 in
    times = pd.date_range("2024-07-10 05:00", periods=12, freq="h", tz="UTC")
    precip = [0.1, 0.0, 0.3, 0.1, 0.0, 0.4, 0.0, 0.2, 0.0, 0.0, 0.0, 0.05]
    obs = _obs(times, precip_in=precip)

    # Act
    out = wf.obs_station_daily(obs, TZ)

    # Assert
    assert out.iloc[0]["precip_in"] == pytest.approx(sum(precip))
    assert out.iloc[0]["precip_max6h_in"] == pytest.approx(1.0)


def test_obs_precip_rolling_window_uses_absolute_time_across_missing_hours():
    # Arrange: hours 0, 1 and 8 reported; the 8 h gap keeps 0.5 out of the first window
    times = pd.DatetimeIndex(["2024-07-10 05:00", "2024-07-10 06:00", "2024-07-10 13:00"], tz="UTC")
    obs = _obs(times, precip_in=[0.2, 0.3, 0.5])

    # Act
    out = wf.obs_station_daily(obs, TZ)

    # Assert
    assert out.iloc[0]["precip_max6h_in"] == pytest.approx(0.5)
    assert out.iloc[0]["precip_in"] == pytest.approx(1.0)


def test_obs_precip_is_nan_when_no_hour_reports_it():
    # Arrange
    times = pd.date_range("2024-07-10 06:00", periods=3, freq="h", tz="UTC")
    obs = _obs(times, temp_f=[60.0, 61.0, 62.0])

    # Act
    out = wf.obs_station_daily(obs, TZ)

    # Assert
    assert np.isnan(out.iloc[0]["precip_in"])
    assert np.isnan(out.iloc[0]["precip_max6h_in"])
    assert out.iloc[0]["ice_accretion_in"] == 0.0


def test_obs_freezing_rain_hours_ice_and_snow_depth():
    # Arrange
    times = pd.date_range("2024-01-10 12:00", periods=5, freq="h", tz="UTC")
    obs = _obs(
        times,
        fzra=[0, 1, 1, 0, 1],
        ice_accretion_in=[np.nan, 0.05, 0.10, np.nan, 0.01],
        snowdepth_in=[2.0, 2.0, 3.0, np.nan, 2.0],
    )

    # Act
    out = wf.obs_station_daily(obs, TZ)

    # Assert
    row = out.iloc[0]
    assert row["fzra_hrs"] == 3
    assert row["ice_accretion_in"] == pytest.approx(0.16)
    assert row["snowdepth_in"] == 3.0


def test_obs_temperature_thresholds_are_applied_in_celsius():
    # Arrange: -15 C is 5 F (not below), -20 C is -4 F; 90 F = 32.2 C is hot, 89 F is not
    times = pd.date_range("2024-01-10 12:00", periods=5, freq="h", tz="UTC")
    obs = _obs(times, temp_f=[5.0, -4.0, 89.0, 90.0, 32.0])

    # Act
    out = wf.obs_station_daily(obs, TZ, cold_c=-15, hot_c=32)

    # Assert
    row = out.iloc[0]
    assert row["cold_hrs"] == 1
    assert row["hot_hrs"] == 1
    assert row["temp_min_c"] == pytest.approx(-20.0)
    assert row["temp_max_c"] == pytest.approx((90 - 32) * 5 / 9)


def test_obs_local_day_boundary_follows_detroit_not_utc():
    # Arrange: 03:00Z is 23:00 on the previous local day in July, 05:00Z is 01:00 local
    times = pd.DatetimeIndex(["2024-07-10 03:00", "2024-07-10 05:00"], tz="UTC")
    obs = _obs(times, precip_in=[1.0, 2.0])

    # Act
    out = wf.obs_station_daily(obs, TZ).set_index("date")

    # Assert
    assert out.loc[pd.Timestamp("2024-07-09"), "precip_in"] == 1.0
    assert out.loc[pd.Timestamp("2024-07-10"), "precip_in"] == 2.0


@pytest.mark.parametrize(
    ("day", "hours"),
    [("2024-03-10", 23), ("2024-11-03", 25), ("2024-07-04", 24)],
)
def test_obs_dst_days_have_23_or_25_hours(day, hours):
    # Arrange
    times = _local_day_hours(day)
    obs = _obs(times, precip_in=0.01)

    # Act
    out = wf.obs_station_daily(obs, TZ)

    # Assert
    assert len(out) == 1
    assert out.iloc[0]["date"] == pd.Timestamp(day)
    assert out.iloc[0]["obs_hours"] == hours
    assert out.iloc[0]["precip_in"] == pytest.approx(0.01 * hours)


def test_obs_station_daily_custom_threshold_names_and_two_stations():
    # Arrange
    times = pd.date_range("2024-07-10 06:00", periods=2, freq="h", tz="UTC")
    obs = pd.concat(
        [_obs(times, "AAA", gust_max_mph=[30.0, 46.0]), _obs(times, "BBB", gust_max_mph=[1, 2])]
    )

    # Act
    out = wf.obs_station_daily(obs, TZ, gust_thresholds=(45.0, 42.5))

    # Assert
    assert {"gust45_hrs", "gust42.5_hrs"} <= set(out.columns)
    assert out.set_index("station").loc["AAA", "gust45_hrs"] == 1
    assert out.set_index("station").loc["BBB", "gust45_hrs"] == 0


# ----------------------------------------------------------------------------- forecasts


def _forecast(run: str, station="KAAA", source="NBS", **overrides) -> pd.DataFrame:
    """One run, 3-hourly valid times from 2024-07-10 00Z to 2024-07-11 06Z (local day D = 8 rows).

    Values are for the eight valid times 06Z..03Z(+1) of local day 2024-07-10; other rows are
    filler that must not leak into the day.
    """
    valid = pd.date_range("2024-07-10 00:00", "2024-07-11 06:00", freq="3h", tz="UTC")
    n = len(valid)
    frame = pd.DataFrame(
        {
            "station": station,
            "run_time": pd.Timestamp(run, tz="UTC"),
            "valid_time": valid,
            "lead_hours": 0.0,
            "forecast_source": source,
            "tmp_f": 70.0,
            "wsp_mph": 5.0,
            "gst_mph": 10.0,
            "q06_in": np.nan,
            "t03": 0.0,
            "t06": np.nan,
            "pzr": 0.0,
            "snow_in": np.nan,
            "ice_in": np.nan,
        }
    )
    in_day = (valid >= pd.Timestamp("2024-07-10 04:00", tz="UTC")) & (
        valid < pd.Timestamp("2024-07-11 04:00", tz="UTC")
    )
    assert in_day.sum() == 8
    for name, values in overrides.items():
        col = pd.Series(np.nan, index=range(n), dtype="float64")
        col[in_day] = values
        frame[name] = col.to_numpy()
    return frame


def _selected(frames: list[pd.DataFrame]) -> pd.DataFrame:
    sel = nbm.select_day_ahead(pd.concat(frames, ignore_index=True), lead_days=1, tz=TZ)
    return sel[sel["target_date"] == D]


def test_fc_daily_uses_three_hours_per_record_and_six_hour_sums():
    # Arrange: eight in-day records at 06,09,12,15,18,21,00,03 UTC
    frame = _forecast(
        "2024-07-09 13:00",
        gst_mph=[10, 20, 30, 41, 45, 52, 35, 20],
        wsp_mph=[5, 6, 7, 8, 9, 10, 11, 12],
        tmp_f=[5, -4, 50, 60, 95, 90, 80, 70],
        q06_in=[0.1, np.nan, 0.2, np.nan, 0.0, np.nan, 0.3, np.nan],
        t03=[0, 10, 20, 30, 40, 50, 60, 5],
        t06=[np.nan, np.nan, 80, np.nan, np.nan, np.nan, np.nan, np.nan],
        pzr=[0, 0, 5, 25, 0, 0, 0, 0],
        snow_in=[0.5, np.nan, 0.5, np.nan, 1.0, np.nan, 0.0, np.nan],
        ice_in=[0.01, np.nan, 0.0, np.nan, 0.02, np.nan, 0.0, np.nan],
    )

    # Act
    out = wf.fc_station_daily(_selected([frame]), TZ, (40, 50), cold_c=-15, hot_c=32)

    # Assert
    assert len(out) == 1
    row = out.iloc[0]
    assert row["station"] == "KAAA"
    assert row["date"] == D
    assert row["gust_max_mph"] == 52
    assert row["wind_max_mph"] == 12
    assert row["gust40_hrs"] == 9  # 41, 45, 52 -> 3 records x 3 h
    assert row["gust50_hrs"] == 3
    assert row["precip_in"] == pytest.approx(0.6)
    assert row["precip_max6h_in"] == pytest.approx(0.3)
    assert row["cold_hrs"] == 3  # -4 F only; 5 F is exactly -15 C
    assert row["hot_hrs"] == 6  # 95 F and 90 F
    assert row["temp_min_c"] == pytest.approx(-20.0)
    assert row["temp_max_c"] == pytest.approx(35.0)
    assert row["snow_in"] == pytest.approx(2.0)
    assert row["ice_in"] == pytest.approx(0.03)
    assert row["pzr_max"] == 25
    assert row["thunder_max"] == 80
    assert row["forecast_source"] == "NBS"
    assert row["issue_run"] == pd.Timestamp("2024-07-09 13:00", tz="UTC")


def test_fc_daily_ignores_runs_issued_after_the_cutoff():
    # Arrange: the 19Z run on D-1 is later than 13Z and carries an absurd gust
    good = _forecast("2024-07-09 13:00", gst_mph=[30] * 8)
    late = _forecast("2024-07-09 19:00", gst_mph=[999] * 8)

    # Act
    out = wf.fc_station_daily(_selected([good, late]), TZ)

    # Assert
    assert out.iloc[0]["gust_max_mph"] == 30
    assert out.iloc[0]["issue_run"] == pd.Timestamp("2024-07-09 13:00", tz="UTC")


def test_fc_daily_gfs_gust_stays_nan_and_hours_are_nan():
    # Arrange
    frame = _forecast("2024-07-09 13:00", source="GFS", gst_mph=[np.nan] * 8)
    frame = frame.drop(columns=["snow_in", "ice_in"])

    # Act
    out = wf.fc_station_daily(_selected([frame]), TZ)

    # Assert
    row = out.iloc[0]
    assert row["forecast_source"] == "GFS"
    assert np.isnan(row["gust_max_mph"])
    assert np.isnan(row["gust40_hrs"])
    assert np.isnan(row["gust50_hrs"])
    assert np.isnan(row["snow_in"])
    assert np.isnan(row["ice_in"])
    assert np.isnan(row["precip_in"])
    assert row["wind_max_mph"] == 5.0


def test_fc_daily_empty_selection_keeps_columns():
    # Arrange
    empty = pd.DataFrame()

    # Act
    out = wf.fc_station_daily(empty, TZ, gust_thresholds=(40, 50))

    # Assert
    assert out.empty
    assert {"station", "date", "gust40_hrs", "pzr_max", "forecast_source", "issue_run"} <= set(
        out.columns
    )


# ----------------------------------------------------------------------------- county level


def _county_stations() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "county_fips": ["26001", "26001", "26003"],
            "station": ["AAA", "BBB", "BBB"],
            "icao": ["KAAA", "KBBB", "KBBB"],
            "distance_km": [10.0, 30.0, 5.0],
            "weight": [0.75, 0.25, 1.0],
        }
    )


def _station_daily() -> pd.DataFrame:
    d1, d2 = pd.Timestamp("2024-07-10"), pd.Timestamp("2024-07-11")
    return pd.DataFrame(
        {
            "station": ["AAA", "BBB", "AAA", "BBB"],
            "date": [d1, d1, d2, d2],
            "gust_max_mph": [40.0, 20.0, 60.0, np.nan],
            "precip_in": [1.0, 3.0, np.nan, np.nan],
        }
    )


def test_county_weighted_uses_inverse_distance_weights():
    # Arrange
    stations, daily = _county_stations(), _station_daily()

    # Act
    out = wf.county_weighted(daily, stations, key="station").set_index(["county_fips", "date"])

    # Assert
    first = pd.Timestamp("2024-07-10")
    assert out.loc[("26001", first), "gust_max_mph"] == pytest.approx(0.75 * 40 + 0.25 * 20)
    assert out.loc[("26001", first), "precip_in"] == pytest.approx(0.75 * 1 + 0.25 * 3)
    assert out.loc[("26001", first), "n_stations"] == 2
    assert out.loc[("26003", first), "gust_max_mph"] == pytest.approx(20.0)
    assert out.loc[("26003", first), "n_stations"] == 1


def test_county_weighted_renormalizes_when_a_station_value_is_missing():
    # Arrange: on the 11th BBB has no gust, so AAA alone defines the county value
    stations, daily = _county_stations(), _station_daily()

    # Act
    out = wf.county_weighted(daily, stations).set_index(["county_fips", "date"])

    # Assert
    second = pd.Timestamp("2024-07-11")
    assert out.loc[("26001", second), "gust_max_mph"] == pytest.approx(60.0)
    assert np.isnan(out.loc[("26001", second), "precip_in"])
    assert np.isnan(out.loc[("26003", second), "gust_max_mph"])
    assert out.loc[("26001", second), "n_stations"] == 2


def test_county_weighted_drops_a_station_absent_for_the_day_and_renormalizes():
    # Arrange: BBB has no row on the 11th at all
    stations = _county_stations()
    daily = _station_daily()
    daily = daily[~((daily["station"] == "BBB") & (daily["date"] == pd.Timestamp("2024-07-11")))]

    # Act
    out = wf.county_weighted(daily, stations).set_index(["county_fips", "date"])

    # Assert
    second = pd.Timestamp("2024-07-11")
    assert out.loc[("26001", second), "gust_max_mph"] == pytest.approx(60.0)
    assert out.loc[("26001", second), "n_stations"] == 1
    assert ("26003", second) not in out.index


def test_county_weighted_matches_icao_key_and_explicit_columns():
    # Arrange
    daily = _station_daily().assign(station=lambda f: "K" + f["station"])

    # Act
    out = wf.county_weighted(daily, _county_stations(), key="icao", value_cols=["gust_max_mph"])

    # Assert
    assert list(out.columns) == ["county_fips", "date", "gust_max_mph", "n_stations"]
    assert len(out) == 4


def test_county_forecast_source_labels_nbs_gfs_and_mixed():
    # Arrange
    day = pd.Timestamp("2024-07-10")
    stations = pd.DataFrame(
        {
            "county_fips": ["1", "1", "2", "2", "3"],
            "station": ["A", "B", "C", "D", "E"],
            "icao": ["KA", "KB", "KC", "KD", "KE"],
            "distance_km": 1.0,
            "weight": [0.5, 0.5, 0.5, 0.5, 1.0],
        }
    )
    daily = pd.DataFrame(
        {
            "station": ["KA", "KB", "KC", "KD", "KE"],
            "date": day,
            "forecast_source": ["NBS", "NBS", "NBS", "GFS", "GFS"],
        }
    )

    # Act
    out = wf.county_forecast_source(daily, stations).set_index("county_fips")

    # Assert
    assert out.loc["1", "forecast_source"] == "NBS"
    assert out.loc["2", "forecast_source"] == "MIXED"
    assert out.loc["3", "forecast_source"] == "GFS"


# ----------------------------------------------------------------------------- windows


def _county_series(values: dict[str, float], county="26001") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "county_fips": county,
            "date": pd.to_datetime(list(values)),
            "precip_in": list(values.values()),
        }
    )


def test_antecedent_windows_end_two_days_before_the_target_day():
    # Arrange: precipitation i inches on 2024-03-(i+1) for i = 0..9 (day D=03-08 has 7)
    days = {f"2024-03-{i + 1:02d}": float(i) for i in range(10)}
    obs = _county_series(days)

    # Act
    out = wf.antecedent_precip(obs, days=(3, 7), end_lag_days=2).set_index("date")

    # Assert: for D = 03-08 the windows end on 03-06 (value 5): 3d = 3+4+5, 7d = 0..5 (partial)
    row = out.loc[pd.Timestamp("2024-03-08")]
    assert row["precip_3d_in"] == pytest.approx(3 + 4 + 5)
    assert row["precip_7d_in"] == pytest.approx(0 + 1 + 2 + 3 + 4 + 5)
    full = out.loc[pd.Timestamp("2024-03-10")]  # window ends 03-08 (value 7)
    assert full["precip_3d_in"] == pytest.approx(5 + 6 + 7)
    assert full["precip_7d_in"] == pytest.approx(sum(range(1, 8)))


def test_antecedent_never_uses_the_day_before_or_the_target_day():
    # Arrange: only D-1 (03-09) and D (03-10) have rain
    days = {f"2024-03-{d:02d}": 0.0 for d in range(1, 9)}
    days.update({"2024-03-09": 5.0, "2024-03-10": 7.0})
    days["2024-03-01"] = np.nan
    obs = _county_series(days)

    # Act
    out = wf.antecedent_precip(obs).set_index("date")

    # Assert
    assert out.loc[pd.Timestamp("2024-03-10"), "precip_3d_in"] == 0.0
    assert out.loc[pd.Timestamp("2024-03-10"), "precip_7d_in"] == 0.0
    assert out.loc[pd.Timestamp("2024-03-11"), "precip_3d_in"] == 5.0  # D-2 is 03-09


def test_antecedent_is_nan_when_only_recent_days_have_values():
    # Arrange: a single value on D-1; the windows ending at D-2 have nothing
    obs = _county_series({"2024-03-01": np.nan, "2024-03-02": np.nan, "2024-03-03": 4.0})

    # Act
    out = wf.antecedent_precip(obs).set_index("date")

    # Assert
    assert np.isnan(out.loc[pd.Timestamp("2024-03-03"), "precip_3d_in"])
    assert np.isnan(out.loc[pd.Timestamp("2024-03-03"), "precip_7d_in"])


def test_trailing_sums_fill_calendar_gaps_and_handle_each_county_separately():
    # Arrange: county A misses 03-02; county B is separate
    a = _county_series({"2024-03-01": 1.0, "2024-03-03": 2.0, "2024-03-04": 4.0})
    b = _county_series({"2024-03-01": 10.0, "2024-03-02": 10.0}, county="26003")
    frame = pd.concat([a, b], ignore_index=True)

    # Act
    out = wf.trailing_sums(frame, "precip_in", [2], 0, "p{n}")

    # Assert
    a_out = out[out["county_fips"] == "26001"].set_index("date")["p2"]
    assert list(a_out.index) == list(pd.date_range("2024-03-01", "2024-03-04"))
    assert a_out.loc[pd.Timestamp("2024-03-03")] == 2.0  # 03-02 missing, 03-03 = 2
    assert a_out.loc[pd.Timestamp("2024-03-04")] == 6.0
    assert out[out["county_fips"] == "26003"]["p2"].iloc[-1] == 20.0


def test_trailing_sums_empty_input_returns_typed_empty_frame():
    # Arrange
    empty = pd.DataFrame({"county_fips": [], "date": [], "x": []})

    # Act
    out = wf.trailing_sums(empty, "x", [3], 2, "x_{n}d")

    # Assert
    assert out.empty
    assert list(out.columns) == ["county_fips", "date", "x_3d"]


def test_effective_gust_and_f_to_c():
    # Arrange
    gust = pd.Series([np.nan, 30.0, np.nan])
    wind = pd.Series([10.0, 20.0, np.nan])

    # Act
    eff = wf.effective_gust(gust, wind)
    celsius = wf.f_to_c(pd.Series([32.0, 212.0, -40.0]))

    # Assert
    assert eff.iloc[0] == 10.0
    assert eff.iloc[1] == 30.0
    assert np.isnan(eff.iloc[2])
    assert list(celsius) == [0.0, 100.0, -40.0]
