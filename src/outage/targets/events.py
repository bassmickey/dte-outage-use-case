"""Storm events per county, and statewide storm grouping.

An event starts at the first hour a county's ``customers_out`` reaches its outage-day threshold
(``targets.outage_min_customers`` and ``targets.outage_min_pct``). Its baseline is the median of
the hourly values over the ``targets.baseline_days`` days before the start. The event ends at the
first hour after the start where ``customers_out`` is back at or below that baseline; a dip to
baseline in the middle of a storm therefore ends one event, and the next burst joins it through
the gap merge. Events whose gap (end to next start) is under ``targets.event_gap_merge_hours``
are merged. The tail runs from the first hour after the peak where ``customers_out`` falls below
``targets.tail_fraction_of_peak`` of the peak, to the event end.

Reads ``county_hour.parquet`` (hourly maxima, zeros included) and ``county_customers.parquet``.
Writes ``events.parquet``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np
import pandas as pd

from outage.config import Config
from outage.contracts import read_table, write_table
from outage.targets.county_targets import normalise_fips, outage_thresholds

log = logging.getLogger(__name__)

EVENT_COLUMNS = [
    "event_id",
    "county_fips",
    "start_ts",
    "peak_ts",
    "end_ts",
    "peak_customers_out",
    "customer_hours",
    "tail_hours",
    "tail_start_ts",
    "baseline",
]
STORM_COLUMNS = [
    "storm_date",
    "start_ts",
    "end_ts",
    "counties_affected",
    "customer_hours",
    "peak_customers_out",
]


def segment_events(
    hourly_series: pd.Series,
    threshold: float,
    baseline_days: float,
    gap_merge_hours: float,
    tail_fraction: float,
    end_floor: float = 0.0,
    max_hours: int | None = None,
) -> pd.DataFrame:
    """Split one county's hourly outage series into events.

    An event ends at the first hour after its start where customers out fall to
    ``max(baseline, end_floor)``. ``end_floor`` (a fraction of the outage threshold) stops
    EAGLE-I's stale, slowly decaying counts from stretching an event over weeks, and
    ``max_hours`` caps the duration of any single raw event.

    ``hourly_series`` must be indexed by a regular hourly tz-aware UTC index, zeros included.
    Gaps are measured in hours (positions), which equals elapsed time on a regular index.

    Returns one row per event with ``start_ts``, ``peak_ts``, ``end_ts``, ``peak_customers_out``,
    ``customer_hours`` (sum of the hourly values from start to end, both included),
    ``tail_start_ts``, ``tail_hours`` (hours from the tail start to the end; 0 when the drop below
    the tail fraction happens at the end or never) and ``baseline``. The frame is empty, but keeps
    its columns and dtypes, when the county never reaches the threshold.
    """
    index = hourly_series.index
    values = hourly_series.to_numpy(dtype=float)
    n = values.size
    window = int(round(baseline_days * 24))
    above = values >= threshold

    # Raw events as [start, end, baseline] positions: a start, then the first later hour at or
    # below the baseline (or the last hour of data when it never returns).
    raw: list[list[float]] = []
    i = 0
    while i < n:
        hits = np.flatnonzero(above[i:])
        if hits.size == 0:
            break
        start = i + int(hits[0])
        history = values[max(0, start - window) : start]
        baseline = float(np.median(history)) if history.size else 0.0
        drops = np.flatnonzero(values[start + 1 :] <= max(baseline, end_floor))
        end = start + 1 + int(drops[0]) if drops.size else n - 1
        if max_hours is not None:
            end = min(end, start + int(max_hours))
        raw.append([start, end, baseline])
        i = end + 1

    merged: list[list[float]] = []
    for start, end, baseline in raw:
        if merged and start - merged[-1][1] < gap_merge_hours:
            merged[-1][1] = end
        else:
            merged.append([start, end, baseline])

    records = []
    for start, end, baseline in merged:
        segment = values[start : end + 1]
        peak = start + int(np.argmax(segment))
        peak_value = float(values[peak])
        below = np.flatnonzero(values[peak + 1 : end + 1] < tail_fraction * peak_value)
        tail = peak + 1 + int(below[0]) if below.size else end
        records.append((start, peak, end, peak_value, float(segment.sum()), tail, baseline))
    pos = pd.DataFrame(
        records,
        columns=[
            "start",
            "peak",
            "end",
            "peak_customers_out",
            "customer_hours",
            "tail",
            "baseline",
        ],
        dtype=float,
    )
    starts = pos["start"].to_numpy(dtype=np.intp)
    peaks = pos["peak"].to_numpy(dtype=np.intp)
    ends = pos["end"].to_numpy(dtype=np.intp)
    tails = pos["tail"].to_numpy(dtype=np.intp)
    return pd.DataFrame(
        {
            "start_ts": index[starts],
            "peak_ts": index[peaks],
            "end_ts": index[ends],
            "peak_customers_out": pos["peak_customers_out"].to_numpy(),
            "customer_hours": pos["customer_hours"].to_numpy(),
            "tail_start_ts": index[tails],
            "tail_hours": (ends - tails).astype(float),
            "baseline": pos["baseline"].to_numpy(),
        }
    )


def top_events(
    events: pd.DataFrame, n: int = 10, tz: str = "America/Detroit", cluster_hours: float = 48.0
) -> pd.DataFrame:
    """Group county events into statewide storms and return the ``n`` largest by customer-hours.

    Events are clustered by start time: an event joins the current storm when it starts within
    ``cluster_hours`` of that storm's first start; otherwise it opens a new storm. (Clustering on
    overlapping [start, end] intervals chains unrelated storms through long tails.)
    ``storm_date`` is the local calendar date (in ``tz``) of the storm's earliest start.
    ``counties_affected`` counts distinct counties, ``customer_hours`` sums the events, and
    ``peak_customers_out`` is the largest single-county peak among the events. A statewide
    simultaneous peak is not computed here, since it needs the hourly data.
    """
    if events.empty:
        return pd.DataFrame(columns=STORM_COLUMNS)
    ordered = events.sort_values("start_ts").reset_index(drop=True)

    groups: list[list[int]] = []
    window = pd.Timedelta(hours=cluster_hours)
    first_start = None
    for pos, start in enumerate(ordered["start_ts"]):
        if first_start is None or start > first_start + window:
            groups.append([pos])
            first_start = start
        else:
            groups[-1].append(pos)

    rows = []
    for members in groups:
        part = ordered.iloc[members]
        earliest = part["start_ts"].iloc[0]
        rows.append(
            {
                "storm_date": earliest.tz_convert(tz).tz_localize(None).normalize(),
                "start_ts": part["start_ts"].min(),
                "end_ts": part["end_ts"].max(),
                "counties_affected": int(part["county_fips"].nunique()),
                "customer_hours": float(part["customer_hours"].sum()),
                "peak_customers_out": float(part["peak_customers_out"].max()),
            }
        )
    storms = pd.DataFrame(rows, columns=STORM_COLUMNS)
    return storms.sort_values("customer_hours", ascending=False, kind="stable").head(n)


def run(cfg: Config, counties: Iterable[str] | None = None) -> dict:
    """Segment every county's hourly outage series and write ``events.parquet``.

    ``counties`` restricts the events to a list of FIPS codes. Returns ``{"events": n}``.
    """
    hour_path = cfg.processed / "county_hour.parquet"
    customers_path = cfg.processed / "county_customers.parquet"
    if not hour_path.is_file():
        raise FileNotFoundError(f"{hour_path} is missing; run build-targets first")
    if not customers_path.is_file():
        raise FileNotFoundError(f"{customers_path} is missing; run download-eaglei first")

    hourly = read_table(hour_path, "county_hour")
    customers = read_table(customers_path, "county_customers")
    thresholds = outage_thresholds(customers, cfg)
    wanted = set(thresholds.index)
    if counties is not None:
        wanted &= normalise_fips(counties)
    hourly = hourly[hourly["county_fips"].isin(wanted)]

    baseline_days = float(cfg.get("targets.baseline_days"))
    gap_hours = float(cfg.get("targets.event_gap_merge_hours"))
    tail_fraction = float(cfg.get("targets.tail_fraction_of_peak"))
    end_fraction = float(cfg.get("targets.event_end_fraction_of_threshold", 0.0))
    max_hours = cfg.get("targets.event_max_hours", None)
    parts: list[pd.DataFrame] = []
    for fips, group in hourly.groupby("county_fips", sort=True):
        series = group.set_index("ts_hour")["customers_out"].sort_index()
        series = series.reindex(
            pd.date_range(series.index[0], series.index[-1], freq="h"), fill_value=0.0
        )
        events = segment_events(
            series,
            float(thresholds[fips]),
            baseline_days,
            gap_hours,
            tail_fraction,
            end_floor=end_fraction * float(thresholds[fips]),
            max_hours=max_hours,
        )
        events.insert(0, "county_fips", fips)
        parts.append(events)
    if not parts:
        raise ValueError("no county-hour rows for the selected counties")

    events = pd.concat(parts, ignore_index=True)
    events["event_id"] = events["county_fips"] + "_" + events["start_ts"].dt.strftime("%Y%m%d%H")
    events = events[EVENT_COLUMNS]
    write_table(events, cfg.processed / "events.parquet", "events")
    log.info("events written: %d", len(events))
    return {"events": int(len(events))}
