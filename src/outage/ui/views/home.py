"""Home: what the app predicts, how much of it is real, and links to the pages."""

from __future__ import annotations

from typing import Any

import streamlit as st

from outage.ui import charts
from outage.ui import data as ui_data
from outage.ui.format import MISSING, fmt_int
from outage.ui.views import common

PAGE_LINKS = (
    ("pages/1_Statewide_Outlook.py", "Statewide Outlook", "Real county outages and forecasts"),
    ("pages/2_Singles_Planner.py", "Singles Planner", "Synthetic circuit risk and crew sweep"),
    ("pages/3_AMI_Signals.py", "AMI Signals", "Synthetic meter signals and waveforms"),
    ("pages/4_Model_Performance.py", "Model Performance", "How well each model did"),
    ("pages/5_About_the_Data.py", "About the Data", "Sources, coverage and the generator"),
)
REAL_VS_SYNTHETIC = (
    (
        "Real",
        "EAGLE-I outages, NOAA ASOS and NBM weather, NOAA Storm Events",
        "County outages, weather and county outage-day forecasts",
    ),
    (
        "Synthetic",
        "Circuits, single-customer outages and AMI signals",
        "Circuit risk, the crew sweep, AMI signals and the AMI gain",
    ),
)
SUMMARY = (
    "This app predicts single-customer outages about 24 hours ahead in Michigan. It uses "
    "day-ahead weather and circuit condition, and compares forecasts with and without Advanced "
    "Metering Infrastructure (AMI) signals. County-level outages and weather are real. Circuit, "
    "single-outage and AMI results are synthetic, so they show how the analysis works and do not "
    "prove what AMI would add on DTE's system."
)


def period_label(years: Any) -> str:
    """Outage-history span such as "2018–2025" from ``[first, last]``; the dash when unknown."""
    if not isinstance(years, (list, tuple)) or not years:
        return MISSING
    first, last = years[0], years[-1]
    return f"{first}–{last}" if first != last else f"{first}"


def real_vs_synthetic_table() -> str:
    """Markdown table of the real and synthetic layers."""
    lines = ["| Layer | Data | Used for |", "| --- | --- | --- |"]
    lines += [f"| {layer} | {data} | {used} |" for layer, data, used in REAL_VS_SYNTHETIC]
    return "\n".join(lines)


def county_count(summary: dict[str, Any], table_rows: int) -> int:
    """Counties covered: from the metrics summary when present, else the county table's rows."""
    value = summary.get("counties")
    return int(value) if value is not None else table_rows


def _content() -> None:
    st.title("Michigan Outage Outlook")
    st.write(SUMMARY)
    metrics = ui_data.load_metrics()
    summary = metrics.get("data_summary") or {}
    county = metrics.get("county") or {}
    skill_value, skill_sub = charts.skill_gauge_text(county.get("skill_retained"))

    counties = ui_data.load_table("app_counties")
    cards = st.columns(3)
    with cards[0]:
        common.kpi(
            "Counties covered",
            fmt_int(county_count(summary, len(counties))),
            "Michigan counties in the county model",
        )
    with cards[1]:
        common.kpi("Years of outage history", period_label(summary.get("eaglei_years")), "EAGLE-I")
    with cards[2]:
        common.kpi("Skill retained, day-ahead", skill_value, skill_sub)

    st.subheader("Pages")
    for path, label, blurb in PAGE_LINKS:
        st.page_link(path, label=label)
        st.caption(blurb)

    st.subheader("What is real and what is synthetic")
    st.markdown(real_vs_synthetic_table())


def render() -> None:
    """Draw the Home page. Shows the "run app-data" notice when the tables are missing."""
    common.no_data_notice()
    _content()
    common.footer()
