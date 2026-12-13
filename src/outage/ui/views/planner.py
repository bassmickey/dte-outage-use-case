"""Singles Planner (SYNTHETIC): circuit risk for one day, the crew sweep it suggests, and the
sweep's backtest against actual singles.

Circuit locations, risks and singles are synthetic and the county forecast behind the work areas
is real. The truck-roll cost is a placeholder until the user enters their own figure.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from outage.sweep import avoided_trips, sweep_list, work_areas
from outage.ui import data as ui_data
from outage.ui import maps
from outage.ui.format import (
    AMI_UPLIFT_CAVEAT,
    COST_PLACEHOLDER_NOTE,
    fmt_int,
    fmt_money,
    fmt_pct,
    fmt_prob,
    fmt_ratio,
)
from outage.ui.views import common

MODEL_M4 = "M4 · without AMI"
MODEL_M5 = "M5 · with AMI"
MODEL_LABELS = (MODEL_M4, MODEL_M5)
MODEL_NAMES = {"M4": MODEL_M4, "M5": MODEL_M5, "M5_cov50": "M5 · 50% AMI"}
COVERAGE_LABELS = ("0%", "50%", "100%")
_M5_MODEL_BY_COVERAGE = {"0%": "M4", "50%": "M5_cov50", "100%": "M5"}
DEFAULT_MAX_SWEPT = 150  # planner opens on a day whose sweep visits at most this many circuits
DRIVER_COLUMNS = ("driver_1", "driver_2", "driver_3")
SWEEP_COLUMNS = (
    "Rank",
    "Circuit",
    "County",
    "Risk",
    "Miles to a work area",
    "Drivers",
)
BACKTEST_COLUMNS = (
    "Model",
    "Test days",
    "Actual singles",
    "Singles captured",
    "Hidden singles",
    "Hidden singles captured",
)


def model_key(model_label: str, coverage_label: str) -> str:
    """Circuit model behind the two radio buttons.

    M4 ignores coverage. M5 maps 0% to M4, 50% to M5_cov50 and 100% to M5.
    """
    if model_label == MODEL_M4:
        return "M4"
    if model_label != MODEL_M5:
        raise ValueError(f"unknown model choice {model_label!r}")
    if coverage_label not in _M5_MODEL_BY_COVERAGE:
        raise ValueError(f"unknown AMI coverage {coverage_label!r}")
    return _M5_MODEL_BY_COVERAGE[coverage_label]


def risk_dates(risk: pd.DataFrame) -> list[dt.date]:
    """Sorted distinct days that have circuit risk rows."""
    return sorted({pd.Timestamp(d).date() for d in risk["date"].unique()})


def default_date(
    risk: pd.DataFrame, sweep_daily: pd.DataFrame | None = None, max_swept: int | None = None
) -> dt.date:
    """The day to open on.

    With the sweep backtest: the day on which the M5 sweep catches the most singles while
    visiting at most ``max_swept`` circuits (on the largest storm days every circuit qualifies,
    which shows nothing). Otherwise, or when no day qualifies: the day with the highest total
    circuit risk over every model. Earliest day on a tie.
    """
    if sweep_daily is not None and max_swept is not None and not sweep_daily.empty:
        days = sweep_daily.loc[
            (sweep_daily["model"] == "M5")
            & (sweep_daily["n_swept"] > 0)
            & (sweep_daily["n_swept"] <= max_swept)
            & (sweep_daily["captured"] > 0)
        ]
        if not days.empty:
            best = days.sort_values(["captured", "date"], ascending=[False, True]).iloc[0]
            return pd.Timestamp(best["date"]).date()
    totals = risk.groupby("date")["risk"].sum()
    return pd.Timestamp(totals.idxmax()).date()


def page_default_date() -> dt.date:
    """:func:`default_date` on the app tables with ``app.planner_max_swept`` from settings."""
    max_swept = int(common.app_config().get("app.planner_max_swept", DEFAULT_MAX_SWEPT))
    return default_date(
        ui_data.load_table("app_circuit_risk"), ui_data.load_table("app_sweep_daily"), max_swept
    )


def map_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy of a circuit day with missing risk read as 0 and missing drivers as "" for the map."""
    out = frame.copy()
    out["risk"] = out["risk"].fillna(0.0)
    for col in DRIVER_COLUMNS:
        out[col] = out[col].fillna("")
    return out


def risk_summary(frame: pd.DataFrame) -> dict[str, float | int | None]:
    """Headline numbers for one circuit day. Circuits without a risk row are not scored."""
    scored = frame["risk"].dropna()
    return {
        "circuits": int(len(frame)),
        "scored": int(len(scored)),
        "mean_risk": float(scored.mean()) if len(scored) else None,
        "expected_singles": float(scored.sum()),
        "actual_singles": int(frame["n_singles"].fillna(0).sum()),
        "actual_circuits": int((frame["n_singles"].fillna(0) > 0).sum()),
    }


def summary_cards(
    summary: dict[str, float | int | None], model_label: str, day: dt.date
) -> list[tuple[str, str, str]]:
    """(label, value, sub) for the four headline cards, values already formatted."""
    return [
        (
            "Circuits shown",
            fmt_int(summary["circuits"]),
            f"{fmt_int(summary['scored'])} with a risk score",
        ),
        (
            "Mean circuit risk",
            fmt_pct(summary["mean_risk"], 1),
            model_label,
        ),
        (
            "Expected circuits with a single",
            fmt_ratio(summary["expected_singles"], 1),
            "sum of circuit risk",
        ),
        (
            "Actual circuits with a single",
            fmt_int(summary["actual_circuits"]),
            f"{fmt_int(summary['actual_singles'])} singles on {day:%b %d, %Y}",
        ),
    ]


def work_point_frame(county_day: pd.DataFrame) -> pd.DataFrame:
    """County day-ahead probabilities, renamed to the ``p_outage`` column ``work_areas`` reads."""
    return county_day.rename(columns={"p_day_ahead": "p_outage"})[["county_fips", "p_outage"]]


def cost_argument(entered: float, placeholder: float) -> float | None:
    """What ``avoided_trips`` should get: None (the placeholder) when the input is unchanged."""
    return None if entered == placeholder else float(entered)


def sweep_table(sweep: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    """Ranked sweep list with readable county names, percentages and driver words."""
    if sweep.empty:
        return pd.DataFrame(columns=list(SWEEP_COLUMNS))
    drivers = (
        sweep[list(DRIVER_COLUMNS)].fillna("").apply(lambda row: common.driver_text(row), axis=1)
    )
    counties = sweep["county_fips"].map(names).fillna(sweep["county_fips"])
    return pd.DataFrame(
        {
            "Rank": sweep["rank"].astype(int).to_numpy(),
            "Circuit": sweep["circuit_id"].to_numpy(),
            "County": counties.to_numpy(),
            "Risk": sweep["risk"].map(fmt_prob).to_numpy(),
            "Miles to a work area": sweep["distance_mi"].map(lambda x: fmt_ratio(x, 1)).to_numpy(),
            "Drivers": drivers.to_numpy(),
        },
        columns=list(SWEEP_COLUMNS),
    )


def _share(part: float, whole: float) -> str:
    return fmt_pct(part / whole if whole else None)


def backtest_table(sweep_daily: pd.DataFrame) -> pd.DataFrame:
    """M4 and M5 over the test days: singles on swept circuits, all and hidden."""
    rows = []
    for model in ("M4", "M5"):
        block = sweep_daily.loc[sweep_daily["model"] == model]
        if block.empty:
            continue
        singles = float(block["singles"].sum())
        hidden = float(block["hidden_singles"].sum())
        rows.append(
            {
                "Model": MODEL_NAMES[model],
                "Test days": fmt_int(len(block)),
                "Actual singles": fmt_int(singles),
                "Singles captured": _share(float(block["captured"].sum()), singles),
                "Hidden singles": fmt_int(hidden),
                "Hidden singles captured": _share(float(block["hidden_captured"].sum()), hidden),
            }
        )
    return pd.DataFrame(rows, columns=list(BACKTEST_COLUMNS))


@st.cache_data(show_spinner=False)
def _date_choices(stamp: int) -> tuple[list[dt.date], dt.date]:
    """Every risk day and the default day, computed once per data build (the table is large)."""
    return risk_dates(ui_data.load_table("app_circuit_risk")), page_default_date()


@st.cache_data(show_spinner=False)
def _circuit_frame(day: dt.date, model: str, stamp: int) -> pd.DataFrame:
    return ui_data.circuit_day(day, model)


@st.cache_data(show_spinner=False)
def _county_frame(day: dt.date, stamp: int) -> pd.DataFrame:
    return ui_data.day_predictions(day)


def _model_controls() -> tuple[str, str]:
    left, right = st.columns(2)
    with left:
        model_label = st.radio("Model", list(MODEL_LABELS), horizontal=True, key="model")
    with right:
        coverage_label = st.radio(
            "AMI coverage",
            list(COVERAGE_LABELS),
            index=len(COVERAGE_LABELS) - 1,
            horizontal=True,
            key="coverage",
            disabled=model_label == MODEL_M4,
        )
    if model_label == MODEL_M4:
        st.caption("M4 uses no AMI signals, so AMI coverage does not apply.")
    elif coverage_label == "0%":
        st.caption("0% AMI coverage uses the same model as M4.")
    return model_label, coverage_label


def _sweep_controls(
    cfg_risk: float, cfg_radius: float, cfg_cost: float
) -> tuple[float, float, float]:
    st.subheader("Crew sweep list")
    st.caption(
        "Work areas are counties whose day-ahead probability reaches the storm threshold in "
        "settings. Circuits within the search radius of a work area, at or above the minimum "
        "risk, make the list. Work areas always use the settings threshold."
    )
    c1, c2, c3 = st.columns(3)
    threshold = c1.slider("Minimum circuit risk", 0.0, 1.0, cfg_risk, 0.01, key="sweep_risk")
    radius = c2.slider("Search radius (miles)", 1.0, 25.0, cfg_radius, 0.5, key="sweep_radius")
    cost = c3.number_input(
        "Cost per return truck roll ($)",
        min_value=0.0,
        value=cfg_cost,
        step=25.0,
        key="sweep_cost",
    )
    st.caption(COST_PLACEHOLDER_NOTE)
    return threshold, radius, cost


def _content() -> None:
    st.title("Singles Planner")
    style = common.map_style()
    common.synthetic_banner()
    risk = ui_data.load_table("app_circuit_risk")
    if risk.empty:
        common.not_available("Circuit risk")
        return

    cfg = common.app_config()
    geojson = ui_data.load_geojson()
    circuits = ui_data.load_table("app_circuits")
    names = ui_data.county_names()

    model_label, coverage_label = _model_controls()
    model = model_key(model_label, coverage_label)
    stamp = common.data_stamp()
    dates, default = _date_choices(stamp)
    day = st.select_slider(
        "Date",
        options=dates,
        value=default,
        format_func=lambda d: f"{d:%b %d, %Y}",
        key="planner_date",
    )

    frame = _circuit_frame(day, model, stamp)
    cards = summary_cards(risk_summary(frame), model_label, day)
    for col, (label, value, sub) in zip(st.columns(4), cards, strict=True):
        with col:
            common.kpi(label, value, sub)
    st.plotly_chart(
        maps.circuit_risk_map(map_frame(frame), map_style=style, geojson=geojson),
        width="stretch",
    )

    cfg_risk = float(cfg.get("sweep.risk_threshold"))
    cfg_cost = float(cfg.get("sweep.default_cost_per_truck_roll"))
    threshold, radius, cost = _sweep_controls(
        cfg_risk, float(cfg.get("sweep.radius_miles")), cfg_cost
    )
    storm_threshold = float(cfg.get("sweep.storm_threshold", cfg_risk))
    work = work_areas(work_point_frame(_county_frame(day, stamp)), circuits, storm_threshold)
    sweep = sweep_list(frame, circuits, work, threshold, radius)
    avoided = avoided_trips(
        sweep,
        cost_per_truck_roll=cost_argument(cost, cfg_cost),
        placeholder_cost=cfg_cost,
    )
    kpis = st.columns(3)
    with kpis[0]:
        common.kpi(
            "Circuits in the sweep",
            fmt_int(avoided["circuits_swept"]),
            f"within {radius:g} miles of a work area",
        )
    with kpis[1]:
        common.kpi(
            "Expected avoided trips",
            fmt_ratio(avoided["expected_avoided_trips"], 1),
            "swept circuits expected to have a single",
        )
    with kpis[2]:
        common.kpi(
            "Estimated savings",
            fmt_money(avoided["estimated_savings"]),
            "placeholder cost" if avoided["cost_is_placeholder"] else "your cost per truck roll",
        )
    st.caption(avoided["note"])

    if sweep.empty:
        st.info("No circuits meet the risk and distance rules on this day.")
    else:
        st.dataframe(sweep_table(sweep, names), hide_index=True, width="stretch")

    st.subheader("How the sweep did in the backtest")
    st.caption(
        "Share of actual singles on test days (2024 to 2025) that fell on a circuit the sweep "
        "covered, with the settings thresholds."
    )
    summary = backtest_table(ui_data.load_table("app_sweep_daily"))
    if summary.empty:
        common.not_available("Sweep backtest")
    else:
        st.dataframe(summary, hide_index=True, width="stretch")
    st.caption(AMI_UPLIFT_CAVEAT)


def render() -> None:
    """Draw the Singles Planner page (stops with a notice when the app tables are missing)."""
    common.no_data_stop()
    _content()
    common.footer()
