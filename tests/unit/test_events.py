"""Offline unit tests for outage.targets.events (hand-made hourly series)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from outage.contracts import read_table, write_table
from outage.targets import events as ev
from outage.targets.county_targets import normalise_fips

pytestmark = pytest.mark.unit


def hourly_series(values, start="2026-01-01"):
    """Regular hourly UTC series with the given customers_out values."""
    # Arrange helper
    index = pd.date_range(start, periods=len(values), freq="h", tz="UTC")
    return pd.Series(np.asarray(values, dtype=float), index=index)


def county_hour_frame(fips, ts, values, capacity):
    """county_hour-style rows for one county."""
    # Arrange helper
    return pd.DataFrame(
        {
            "county_fips": fips,
            "ts_hour": ts,
            "customers_out": np.asarray(values, dtype=float),
            "pct_out": np.asarray(values, dtype=float) / capacity,
        }
    )


def customers_table(capacity):
    """county_customers-style table from a {fips: customers} mapping."""
    # Arrange helper
    return pd.DataFrame(
        {"county_fips": list(capacity), "customers": [float(v) for v in capacity.values()]}
    )


def segment(series, threshold=50, baseline_days=7, gap=12, tail=0.10):
    """Call segment_events with the configured defaults."""
    # Arrange helper
    return ev.segment_events(series, threshold, baseline_days, gap, tail)


def test_segment_uses_seven_day_baseline_gap_and_tail_duration():
    # Arrange: first week 40 (below threshold), second week 10 (the baseline window),
    # then a storm starting at hour 336.
    values = np.zeros(345)
    values[:168] = 40.0
    values[168:336] = 10.0
    values[336:342] = [100, 200, 120, 50, 15, 8]
    series = hourly_series(values)
    # Act
    events = segment(series)
    # Assert
    assert len(events) == 1
    row = events.iloc[0]
    assert row["start_ts"] == series.index[336]
    assert row["peak_ts"] == series.index[337]
    assert row["end_ts"] == series.index[341]
    assert row["peak_customers_out"] == 200
    assert row["customer_hours"] == 493
    assert row["baseline"] == 10
    assert row["tail_start_ts"] == series.index[340]  # first hour below 10% of 200 (= 20)
    assert row["tail_hours"] == 1


@pytest.mark.parametrize(("gap", "merged"), [(11, True), (12, False)])
def test_events_separated_by_less_than_twelve_hours_merge_and_longer_gaps_do_not(gap, merged):
    # Arrange: burst A is hours 200-202 (ends at the zero in hour 202); burst B starts `gap` hours
    # after that end.
    values = np.zeros(260)
    values[200:202] = [100.0, 80.0]
    values[202 + gap] = 60.0
    series = hourly_series(values)
    # Act
    events = segment(series)
    # Assert
    if merged:
        assert len(events) == 1
        assert events.iloc[0]["start_ts"] == series.index[200]
        assert events.iloc[0]["end_ts"] == series.index[202 + gap + 1]
        assert events.iloc[0]["peak_customers_out"] == 100
        assert events.iloc[0]["customer_hours"] == 240
    else:
        assert len(events) == 2
        assert events.iloc[0]["end_ts"] == series.index[202]
        assert events.iloc[1]["start_ts"] == series.index[202 + gap]


def test_tail_is_zero_when_the_drop_below_ten_percent_happens_at_the_end():
    # Arrange
    values = np.zeros(10)
    values[2:6] = [100, 200, 150, 0]
    series = hourly_series(values)
    # Act
    events = segment(series)
    # Assert
    row = events.iloc[0]
    assert row["end_ts"] == series.index[5]
    assert row["tail_start_ts"] == series.index[5]
    assert row["tail_hours"] == 0
    assert row["customer_hours"] == 450


def test_event_still_active_at_end_of_data_ends_on_last_hour_with_baseline_zero():
    # Arrange: the event starts at the first hour, so there is no history and the baseline is 0
    series = hourly_series([100.0, 200.0])
    # Act
    events = segment(series)
    # Assert
    row = events.iloc[0]
    assert row["baseline"] == 0
    assert row["end_ts"] == series.index[-1]
    assert row["peak_ts"] == series.index[-1]
    assert row["tail_hours"] == 0


def test_no_threshold_crossing_gives_an_empty_frame_with_the_event_columns():
    # Arrange
    series = hourly_series(np.zeros(48))
    # Act
    events = segment(series)
    # Assert
    assert events.empty
    assert "start_ts" in events.columns
    assert "tail_hours" in events.columns


def test_run_writes_event_ids_and_respects_county_filter(cfg):
    # Arrange: 26163 (threshold 100) has a storm; 26115 (threshold 50) has a short burst
    ts = pd.date_range("2026-01-05", periods=24, freq="h", tz="UTC")
    big = np.zeros(24)
    big[5:9] = [150, 300, 25, 0]
    small = np.zeros(24)
    small[10] = 60
    hourly = pd.concat(
        [
            county_hour_frame("26163", ts, big, 20000.0),
            county_hour_frame("26115", ts, small, 5000.0),
        ],
        ignore_index=True,
    )
    write_table(hourly, cfg.processed / "county_hour.parquet", "county_hour")
    write_table(
        customers_table({"26163": 20000.0, "26115": 5000.0}),
        cfg.processed / "county_customers.parquet",
        "county_customers",
    )
    # Act
    result = ev.run(cfg)
    events = read_table(cfg.processed / "events.parquet", "events")
    filtered = ev.run(cfg, counties=["26115"])
    # Assert
    assert result == {"events": 2}
    assert set(events["event_id"]) == {"26163_2026010505", "26115_2026010510"}
    big_event = events[events["county_fips"] == "26163"].iloc[0]
    assert (
        big_event["tail_hours"] == 1
    )  # 25 is below 10% of 300 but above the 20-customer floor; end is hour 8
    assert filtered == {"events": 1}
    assert set(read_table(cfg.processed / "events.parquet", "events")["county_fips"]) == {"26115"}


def test_run_raises_when_county_hour_is_missing(cfg):
    # Arrange
    write_table(
        customers_table({"26163": 20000.0}),
        cfg.processed / "county_customers.parquet",
        "county_customers",
    )
    # Act / Assert
    with pytest.raises(FileNotFoundError, match="build-targets"):
        ev.run(cfg)


def test_run_raises_when_customers_table_is_missing(cfg):
    # Arrange
    ts = pd.date_range("2026-01-05", periods=3, freq="h", tz="UTC")
    write_table(
        county_hour_frame("26163", ts, [0.0, 0.0, 0.0], 20000.0),
        cfg.processed / "county_hour.parquet",
        "county_hour",
    )
    # Act / Assert
    with pytest.raises(FileNotFoundError, match="download-eaglei"):
        ev.run(cfg)


def test_run_raises_when_no_selected_county_has_hourly_rows(cfg):
    # Arrange
    ts = pd.date_range("2026-01-05", periods=3, freq="h", tz="UTC")
    write_table(
        county_hour_frame("26163", ts, [0.0, 0.0, 0.0], 20000.0),
        cfg.processed / "county_hour.parquet",
        "county_hour",
    )
    write_table(
        customers_table({"26163": 20000.0}),
        cfg.processed / "county_customers.parquet",
        "county_customers",
    )
    # Act / Assert
    with pytest.raises(ValueError, match="selected counties"):
        ev.run(cfg, counties=["99999"])


def _event(fips, start, end, hours, peak):
    """One county event row for top_events."""
    # Arrange helper
    return {
        "county_fips": fips,
        "start_ts": pd.Timestamp(start, tz="UTC"),
        "end_ts": pd.Timestamp(end, tz="UTC"),
        "customer_hours": float(hours),
        "peak_customers_out": float(peak),
    }


def test_top_events_chains_overlaps_into_storms_and_ranks_by_customer_hours():
    # Arrange: storm one chains three counties (the third starts before the chain's end).
    # Its earliest start is 03:00 UTC on Jan 5, which is Jan 4 locally. Storm two is separate.
    events = pd.DataFrame(
        [
            _event("26163", "2026-01-05 03:00", "2026-01-05 12:00", 500, 900),
            _event("26115", "2026-01-05 10:00", "2026-01-06 02:00", 300, 400),
            _event("26161", "2026-01-06 00:30", "2026-01-06 03:00", 100, 150),
            _event("26099", "2026-02-01 12:00", "2026-02-01 18:00", 1200, 700),
        ]
    )
    # Act
    storms = ev.top_events(events, n=10)
    top_one = ev.top_events(events, n=1)
    # Assert
    assert storms["storm_date"].tolist() == [pd.Timestamp("2026-02-01"), pd.Timestamp("2026-01-04")]
    assert storms["counties_affected"].tolist() == [1, 3]
    assert storms["customer_hours"].tolist() == [1200.0, 900.0]
    assert storms["peak_customers_out"].tolist() == [700.0, 900.0]
    assert len(top_one) == 1
    assert top_one.iloc[0]["storm_date"] == pd.Timestamp("2026-02-01")


def test_top_events_returns_empty_frame_with_storm_columns_when_no_events():
    # Arrange
    events = pd.DataFrame([_event("26163", "2026-01-05 03:00", "2026-01-05 04:00", 1, 1)]).iloc[0:0]
    # Act
    storms = ev.top_events(events)
    # Assert
    assert storms.empty
    assert "customer_hours" in storms.columns


def test_normalise_fips_restores_leading_zeros():
    # Arrange
    raw = ["2611", " 26163 "]
    # Act
    result = normalise_fips(raw)
    # Assert
    assert result == {"02611", "26163"}


def test_end_floor_and_max_hours_bound_stale_tails():
    # Arrange: a 300-customer peak followed by a stale count of 30 that never clears
    index = pd.date_range("2026-03-01", periods=400, freq="h", tz="UTC")
    values = np.zeros(400)
    values[200] = 300
    values[201:] = 30
    series = pd.Series(values, index=index)
    # Act
    unbounded = ev.segment_events(series, 100, 7, 12, 0.1)
    floored = ev.segment_events(series, 100, 7, 12, 0.1, end_floor=40)
    capped = ev.segment_events(series, 100, 7, 12, 0.1, max_hours=48)
    # Assert
    assert unbounded.iloc[0]["end_ts"] == index[-1]
    assert floored.iloc[0]["end_ts"] == index[201]
    assert capped.iloc[0]["end_ts"] == index[248]
