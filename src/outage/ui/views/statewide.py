"""Statewide Outlook (real data): actual county outages against the day-ahead forecasts.

A window is either one storm event or a date range of up to seven Detroit calendar days. The
left map shows what happened, the right map shows the forecast for one day of that window, and
the table lists each county for that day.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from outage.ui import charts
from outage.ui import data as ui_data
from outage.ui.format import REAL_DATA_NOTE, fmt_int, fmt_prob
from outage.ui.maps import actual_outage_map, add_storm_reports, predicted_risk_map
from outage.ui.views import common

MAX_WINDOW_DAYS = 7
DEFAULT_WINDOW_DAYS = 3
MODE_STORM = "Storm event"
MODE_RANGE = "Date range"
DAY_AHEAD = "Day-ahead forecast"
PERFECT = "Perfect forecast"
PREDICTION_COLUMNS = {DAY_AHEAD: "p_day_ahead", PERFECT: "p_perfect"}
DRIVER_COLUMNS = ("driver_1", "driver_2", "driver_3")
COUNTY_COLUMNS = (
    "County",
    "P(outage day)",
    "Predicted customer-hours",
    "Actual outage day",
    "Actual customer-hours",
    "Top drivers",
)


@dataclass(frozen=True)
class Window:
    """A stretch of time to show: UTC hours [start_ts, end_ts) and Detroit days start..end."""

    start_ts: pd.Timestamp
    end_ts: pd.Timestamp
    start_day: dt.date
    end_day: dt.date


def clamp_window(
    start: dt.date, end: dt.date, max_days: int = MAX_WINDOW_DAYS
) -> tuple[dt.date, dt.date, bool]:
    """Order two days and cap the window at ``max_days`` calendar days, both ends inclusive.

    Returns ``(start, end, clamped)``. A reversed pair is swapped; a longer span keeps its
    start day and ends on the last allowed day, and ``clamped`` is True.
    """
    if end < start:
        start, end = end, start
    last_allowed = start + dt.timedelta(days=max_days - 1)
    if end > last_allowed:
        return start, last_allowed, True
    return start, end, False


def as_range(value: object, fallback: dt.date) -> tuple[dt.date, dt.date]:
    """Start and end days from a ``st.date_input`` value (one day, a one-item pair or a pair)."""
    if isinstance(value, dt.date):
        return value, value
    days = list(value) if isinstance(value, (list, tuple)) else []
    if not days:
        return fallback, fallback
    return days[0], days[-1]


def window_days(start: dt.date, end: dt.date) -> list[dt.date]:
    """Every Detroit calendar day from ``start`` to ``end``, both inclusive."""
    return [stamp.date() for stamp in pd.date_range(pd.Timestamp(start), pd.Timestamp(end))]


def _local_midnight(day: object) -> pd.Timestamp:
    """The UTC instant of local (Detroit) midnight at the start of ``day``."""
    return pd.Timestamp(day).tz_localize(ui_data.LOCAL_TZ).tz_convert("UTC")


def day_window(start: dt.date, end: dt.date) -> Window:
    """UTC bounds of whole Detroit days ``start`` to ``end``, both inclusive."""
    return Window(
        start_ts=_local_midnight(start),
        end_ts=_local_midnight(pd.Timestamp(end) + pd.Timedelta(days=1)),
        start_day=start,
        end_day=end,
    )


def storm_window(row: pd.Series) -> Window:
    """The storm's own hours (its last hour included) and its first and last Detroit days."""
    return Window(
        start_ts=pd.Timestamp(row["start_ts"]).tz_convert("UTC"),
        end_ts=pd.Timestamp(row["end_ts"]).tz_convert("UTC") + pd.Timedelta(hours=1),
        start_day=pd.Timestamp(row["start_date"]).date(),
        end_day=pd.Timestamp(row["end_date"]).date(),
    )


def storm_order(storms: pd.DataFrame) -> pd.DataFrame:
    """Storms with the largest customer-hours first (the order of the storm picker)."""
    return storms.sort_values("customer_hours", ascending=False).reset_index(drop=True)


def daily_dates(daily: pd.DataFrame) -> list[dt.date]:
    """Sorted distinct calendar days that have county rows."""
    return sorted({pd.Timestamp(d).date() for d in daily["date"].unique()})


def default_window(storms: pd.DataFrame, dates: list[dt.date]) -> tuple[dt.date, dt.date]:
    """Three days from the start of the largest storm, kept inside the available days."""
    first, last = dates[0], dates[-1]
    start = first
    if not storms.empty:
        start = pd.Timestamp(storm_order(storms).iloc[0]["start_date"]).date()
    start = min(max(start, first), last)
    end = min(start + dt.timedelta(days=DEFAULT_WINDOW_DAYS - 1), last)
    return start, end


def peak_day_index(daily: pd.DataFrame, days: list[dt.date]) -> int:
    """Position in ``days`` of the day with the most actual customer-hours (0 if none known)."""
    if not days or daily.empty or "customer_hours" not in daily.columns:
        return 0
    when = pd.to_datetime(daily["date"]).dt.date
    totals = daily.loc[when.isin(days)].groupby(when)["customer_hours"].sum()
    if totals.empty or not (totals > 0).any():
        return 0
    return days.index(totals.idxmax())


def prediction_column(label: str) -> str:
    """Daily table column behind a prediction-input choice."""
    return PREDICTION_COLUMNS[label]


def forecast_label(day: dt.date) -> str:
    """Picker label: the forecast day and the day it was issued (the day before)."""
    issued = day - dt.timedelta(days=1)
    return f"{day:%a %b %d} (forecast issued {issued:%a %b %d})"


def reports_in_window(reports: pd.DataFrame, window: Window) -> pd.DataFrame:
    """Storm reports whose Detroit day falls inside the window."""
    days = reports["date"]
    keep = (days >= pd.Timestamp(window.start_day)) & (days <= pd.Timestamp(window.end_day))
    return reports.loc[keep]


def county_table(day: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """One row per county for a forecast day, highest probability first, formatted for display."""
    if day.empty:
        return pd.DataFrame(columns=list(COUNTY_COLUMNS))
    ordered = day.sort_values([value_col, "county"], ascending=[False, True], na_position="last")
    drivers = (
        ordered[list(DRIVER_COLUMNS)].fillna("").apply(lambda row: common.driver_text(row), axis=1)
    )
    return pd.DataFrame(
        {
            "County": ordered["county"].to_numpy(),
            "P(outage day)": ordered[value_col].map(fmt_prob).to_numpy(),
            "Predicted customer-hours": ordered["customer_hours_pred"].map(fmt_int).to_numpy(),
            "Actual outage day": np.where(ordered["y_outage_day"].astype(bool), "Yes", "No"),
            "Actual customer-hours": ordered["customer_hours"].map(fmt_int).to_numpy(),
            "Top drivers": drivers.to_numpy(),
        },
        columns=list(COUNTY_COLUMNS),
    )


@st.cache_data(show_spinner=False)
def _actual_hourly(start_ts: pd.Timestamp, end_ts: pd.Timestamp, stamp: int) -> pd.DataFrame:
    return ui_data.storm_hourly(start_ts, end_ts)


@st.cache_data(show_spinner=False)
def _statewide(start_ts: pd.Timestamp, end_ts: pd.Timestamp, stamp: int) -> pd.DataFrame:
    return ui_data.statewide_hourly(start_ts, end_ts)


@st.cache_data(show_spinner=False)
def _day_frame(day: dt.date, stamp: int) -> pd.DataFrame:
    return ui_data.day_predictions(day)


def _window_controls(storms: pd.DataFrame, dates: list[dt.date]) -> Window | None:
    """Storm or date-range picker. Returns None when there is nothing to pick from."""
    mode = st.radio("Choose", [MODE_STORM, MODE_RANGE], horizontal=True, key="statewide_mode")
    if mode == MODE_STORM:
        if storms.empty:
            common.not_available("Storm list")
            return None
        ordered = storm_order(storms)
        index = st.selectbox(
            "Storm event",
            options=list(range(len(ordered))),
            format_func=lambda i: str(ordered.iloc[i]["label"]),
            key="storm",
        )
        return storm_window(ordered.iloc[index])

    default = default_window(storms, dates)
    picked = st.date_input(
        f"Dates (up to {MAX_WINDOW_DAYS} days)",
        value=default,
        min_value=dates[0],
        max_value=dates[-1],
        key="date_range",
    )
    start, end = as_range(picked, default[0])
    start, end, clamped = clamp_window(start, end)
    if clamped:
        st.warning(f"Windows are limited to {MAX_WINDOW_DAYS} days. Showing {start} to {end}.")
    return day_window(start, end)


def _content() -> None:
    st.title("Statewide Outlook")
    st.caption(REAL_DATA_NOTE)
    style = common.map_style()
    geojson = ui_data.load_geojson()
    storms = ui_data.load_table("app_storms")
    daily = ui_data.load_table("app_county_daily")
    dates = daily_dates(daily)
    if not dates:
        common.not_available("Daily county outlook")
        return

    window = _window_controls(storms, dates)
    if window is None:
        return
    stamp = common.data_stamp()
    show_reports = st.checkbox("Show storm reports", key="show_reports")
    pred_label = st.radio(
        "Prediction input", [DAY_AHEAD, PERFECT], horizontal=True, key="pred_input"
    )
    value_col = prediction_column(pred_label)
    days = window_days(window.start_day, window.end_day)
    day = st.selectbox(
        "Forecast day",
        options=days,
        index=peak_day_index(daily, days),
        format_func=forecast_label,
        key=f"pred_day_{window.start_day}_{window.end_day}",
    )

    actual = actual_outage_map(
        _actual_hourly(window.start_ts, window.end_ts, stamp),
        geojson,
        max_frames=common.max_frames(),
        map_style=style,
    )
    if show_reports:
        reports = reports_in_window(ui_data.load_table("app_storm_reports"), window)
        actual = add_storm_reports(actual, reports)

    day_frame = _day_frame(day, stamp)
    left, right = st.columns(2)
    with left:
        st.markdown("**Actual county outages (EAGLE-I)**")
        st.plotly_chart(actual, width="stretch")
    with right:
        st.markdown(f"**{pred_label}, {forecast_label(day)}**")
        if not day_frame.empty and day_frame[value_col].notna().any():
            forecast = predicted_risk_map(
                day_frame,
                geojson,
                value_col,
                map_style=style,
            )
            st.plotly_chart(forecast, width="stretch")
        else:
            common.not_available("Predictions for this day")

    statewide = _statewide(window.start_ts, window.end_ts, stamp)
    st.plotly_chart(charts.statewide_line(statewide), width="stretch")

    st.subheader(f"Counties on {day:%b %d, %Y}")
    st.dataframe(county_table(day_frame, value_col), hide_index=True, width="stretch")


def render() -> None:
    """Draw the Statewide Outlook page (stops with a notice when the app tables are missing)."""
    common.no_data_stop()
    _content()
    common.footer()
