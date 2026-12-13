"""Tomorrow: the planner's landing page for one forecast day.

Four numbers (counties at elevated risk, expected singles, circuits to sweep, AMI alerts), what
changed since the day before, the ten circuits most likely to leave a single and why, and
links to the other pages. County risk is REAL; circuit and AMI numbers are SYNTHETIC.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitPageNotFoundError

from outage.ui import data as ui_data
from outage.ui.format import REAL_DATA_NOTE, fmt_delta, fmt_int, fmt_pct, fmt_prob, fmt_ratio
from outage.ui.views import common, planner

HOME_MODEL = "M5"  # the circuit model behind the circuit numbers on this page (with AMI)
TOP_N = 10
KPI_KEYS = ("counties", "expected_singles", "sweep", "alerts")
DELTA_DIGITS = {"counties": 0, "expected_singles": 1, "sweep": 0, "alerts": 0}
TOP_COLUMNS = ("Circuit", "County", "Customers", "Risk", "Why")
REAL_VS_SYNTHETIC = (
    (
        "Real",
        "EAGLE-I outages, NOAA ASOS and NBM weather, NOAA Storm Events",
        "County outages, weather and county outage-day forecasts",
    ),
    (
        "Synthetic",
        "Circuits, condition records, single-customer outages and AMI signals",
        "Circuit risk, the crew sweep, the reasons and AMI alerts",
    ),
)
REAL_NOTE = (
    "What is real: the county outage history and the county forecast behind the elevated-risk "
    "count. Everything about circuits (risk, condition, AMI) is synthetic and illustrative."
)


def real_vs_synthetic_table() -> str:
    """Markdown table of the real and synthetic layers."""
    lines = ["| Layer | Data | Used for |", "| --- | --- | --- |"]
    lines += [f"| {layer} | {data} | {used} |" for layer, data, used in REAL_VS_SYNTHETIC]
    return "\n".join(lines)


def page_links() -> list[tuple[str, str, str, str]]:
    """(script path for st.page_link, title, icon, blurb) for every page except this one."""
    return [
        (f"sections/{spec.script}", spec.title, spec.icon, spec.blurb)
        for spec in common.PAGES
        if not spec.default
    ]


def day_kpis(
    county_day: pd.DataFrame,
    frame: pd.DataFrame,
    circuits: pd.DataFrame,
    alerts: pd.DataFrame,
    *,
    storm_threshold: float,
    risk_threshold: float,
    radius_miles: float,
) -> dict[str, float]:
    """The four headline numbers for one day.

    ``counties``: counties whose day-ahead outage probability is at or above
    ``storm_threshold``. ``expected_singles``: sum of circuit risk. ``sweep``: circuits the sweep
    rules recommend. ``alerts``: AMI alerts (high and medium).
    """
    _, sweep = planner.day_sweep(
        frame,
        circuits,
        county_day,
        storm_threshold=storm_threshold,
        risk_threshold=risk_threshold,
        radius_miles=radius_miles,
    )
    return {
        "counties": float((county_day["p_day_ahead"] >= storm_threshold).sum()),
        "expected_singles": float(frame["risk"].sum()),
        "sweep": float(len(sweep)),
        "alerts": float(len(alerts)),
    }


def kpi_deltas(today: dict[str, float], before: dict[str, float] | None) -> dict[str, float | None]:
    """Change of each KPI since the day before; None when there is no day before."""
    if before is None:
        return dict.fromkeys(KPI_KEYS)
    return {key: today[key] - before[key] for key in KPI_KEYS}


def delta_text(key: str, delta: float | None) -> str | None:
    """Signed change for ``st.metric``; None (no arrow) when the day before is not available."""
    return None if delta is None else fmt_delta(delta, DELTA_DIGITS[key])


def top_circuits(
    frame: pd.DataFrame,
    condition: pd.DataFrame,
    county_day: pd.DataFrame,
    counts: pd.DataFrame,
    names: dict[str, str],
    window_days: int,
    n: int = TOP_N,
) -> pd.DataFrame:
    """The ``n`` circuits with the highest risk, with the plain-language reason for each."""
    ranked = frame.dropna(subset=["risk"]).sort_values(
        ["risk", "circuit_id"], ascending=[False, True]
    )
    top = planner.with_context(ranked.head(n), condition, county_day, counts, window_days)
    return pd.DataFrame(
        {
            "Circuit": top["circuit_id"],
            "County": top["county_fips"].map(names).fillna(top["county_fips"]),
            "Customers": top["n_customers"].map(fmt_int),
            "Risk": top["risk"].map(fmt_prob),
            "Why": top["why"],
        },
        columns=list(TOP_COLUMNS),
    ).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def _alerts(day: dt.date, stamp: int) -> pd.DataFrame:
    return ui_data.ami_alerts(day, **planner.ami_settings())


@st.cache_data(show_spinner=False)
def _kpis(day: dt.date, stamp: int) -> dict[str, float]:
    settings = planner.sweep_settings()
    return day_kpis(
        planner.county_frame(day, stamp),
        planner.circuit_frame(day, HOME_MODEL, stamp),
        ui_data.load_table("app_circuits"),
        _alerts(day, stamp),
        storm_threshold=settings["storm_threshold"],
        risk_threshold=settings["risk_threshold"],
        radius_miles=settings["radius_miles"],
    )


def _page_link(path: str, title: str, icon: str, blurb: str) -> None:
    """Link to another page; plain text when this script runs outside the navigation bar."""
    try:
        st.page_link(path, label=title, icon=icon, help=blurb)
    except StreamlitPageNotFoundError:
        st.markdown(f"**{title}**: {blurb}")


def _kpi_cards(values: dict[str, float], settings: dict[str, Any], alerts: pd.DataFrame) -> None:
    high = int((alerts["severity"] == "high").sum())
    cards = (
        (
            "Counties at elevated risk",
            fmt_int(values["counties"]),
            f"chance of an outage day {fmt_pct(settings['storm_threshold'])} or more (real)",
        ),
        (
            "Expected singles",
            fmt_ratio(values["expected_singles"], 1),
            "sum of circuit risk, with AMI (synthetic)",
        ),
        (
            "Circuits to sweep",
            fmt_int(values["sweep"]),
            f"risk {fmt_pct(settings['risk_threshold'])}+ within {settings['radius_miles']:g} "
            "miles of a work area",
        ),
        (
            "AMI alerts",
            fmt_int(values["alerts"]),
            f"{fmt_int(high)} high, {fmt_int(values['alerts'] - high)} medium",
        ),
    )
    for col, (label, value, sub) in zip(st.columns(4), cards, strict=True):
        with col:
            common.kpi(label, value, sub)


def _changes(values: dict[str, float], deltas: dict[str, float | None], before: dt.date) -> None:
    st.subheader("What changed since yesterday")
    labels = {
        "counties": "Counties at elevated risk",
        "expected_singles": "Expected singles",
        "sweep": "Circuits to sweep",
        "alerts": "AMI alerts",
    }
    for col, key in zip(st.columns(4), KPI_KEYS, strict=True):
        shown = fmt_ratio(values[key], 1) if key == "expected_singles" else fmt_int(values[key])
        col.metric(
            labels[key],
            shown,
            delta=delta_text(key, deltas[key]),
            delta_color="inverse",
            border=True,
        )
    if all(delta is None for delta in deltas.values()):
        st.caption(f"No forecast for {before:%b %d}, so there is nothing to compare with.")
    else:
        st.caption(
            f"Compared with the {before:%b %d} outlook. More is worse, so increases are red."
        )


def _content() -> None:
    st.title("Tomorrow")
    common.synthetic_banner()
    stamp = common.data_stamp()
    days = planner.circuit_days(stamp)
    if not days:
        common.not_available("Circuit risk")
        return

    day = common.issue_date(days, "home")
    settings = planner.sweep_settings()
    values = _kpis(day, stamp)
    alerts = _alerts(day, stamp)
    _kpi_cards(values, settings, alerts)
    st.caption(REAL_NOTE)

    before = day - dt.timedelta(days=1)
    deltas = kpi_deltas(values, _kpis(before, stamp) if before in days else None)
    _changes(values, deltas, before)

    st.subheader(f"Top {TOP_N} circuits for a single")
    ami = planner.ami_settings()
    window = int(ami["window_days"])
    table = top_circuits(
        planner.circuit_frame(day, HOME_MODEL, stamp),
        planner.condition_frame(day, stamp),
        planner.county_frame(day, stamp),
        planner.ami_counts_frame(day, int(ami["lag_days"]), window, stamp),
        ui_data.county_names(),
        window,
    )
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("The full ranked list, by work area, is on the Crew Plan page.")

    st.subheader("Go to")
    for col, (path, title, icon, blurb) in zip(
        st.columns(len(page_links())), page_links(), strict=True
    ):
        with col:
            _page_link(path, title, icon, blurb)

    with st.expander("What is real and what is synthetic"):
        st.markdown(real_vs_synthetic_table())
        st.caption(REAL_DATA_NOTE)


def render() -> None:
    """Draw the Tomorrow page. Shows the "run app-data" notice when the tables are missing."""
    common.no_data_stop()
    _content()
    common.footer()
