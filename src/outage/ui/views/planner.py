"""Crew Plan (SYNTHETIC circuits, REAL county forecast): work areas ranked by expected work, a
ranked sweep list for each, and the plain-language reason a circuit is on the list.

Work areas are the DTE-territory counties whose day-ahead outage probability is at or above
the storm threshold (the real county model). Circuit locations, risks, condition records and
AMI signals are synthetic. The truck-roll cost is a placeholder until the user enters their
own figure. Home reuses the helpers here for its top-10 table and its sweep count.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from outage.sweep import avoided_trips, haversine_miles, sweep_list, work_areas
from outage.ui import data as ui_data
from outage.ui import maps
from outage.ui.charts import pretty_feature
from outage.ui.format import (
    AMI_UPLIFT_CAVEAT,
    COST_PLACEHOLDER_NOTE,
    REAL_DATA_NOTE,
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
DRIVER_COLUMNS = ("driver_1", "driver_2", "driver_3")

# "Why" thresholds: a fact is only mentioned when it is notable.
TRIM_OVERDUE_MIN_YRS = 0.0  # mentioned when the trim is overdue by more than this
CANOPY_MIN_SHARE = 0.40  # tree canopy over the circuit (tree_canopy_pct is a 0-1 share)
GUST_MIN_MPH = 40.0  # day-ahead forecast gust for the circuit's county
AMI_SAGS_MIN = 1  # sags in the AMI window
AMI_SIGNATURES_MIN = 1  # incipient-fault signatures in the AMI window
OLD_POLES_MIN_SHARE = 0.25  # share of poles over 60 years old
DEFAULT_AMI_WINDOW_DAYS = 7
NO_WHY = "no standout factor"
WHY_SEPARATOR = " · "
# County day-ahead gust column in app_county_daily, first match wins (absent: no gust fact).
GUST_COLUMNS = ("fc1_gust_max_mph", "gust_max_mph")
# Words of each fact; a SHAP driver phrase that contains one is dropped (the fact says it better).
_TOPICS = {
    "trim": "trim",
    "canopy": "canopy",
    "gust": "gust",
    "sags": "sag",
    "signatures": "signature",
    "poles": "pole",
}

MAX_AREA_LISTS = 10  # expanders drawn; the all-areas CSV holds every work area
AREA_COLUMNS = (
    "Work area",
    "Chance of an outage day",
    "Expected customer-hours out",
    "Circuits to sweep",
    "Expected singles",
)
EXPORT_COLUMNS = (
    "Work area",
    "Rank",
    "Circuit",
    "County",
    "Customers",
    "Risk",
    "Expected singles",
    "Miles to work area",
    "Why",
)
SWEEP_COLUMNS = tuple(c for c in EXPORT_COLUMNS if c != "Work area")
BACKTEST_COLUMNS = (
    "Model",
    "Test days",
    "Actual singles",
    "Singles captured",
    "Hidden singles",
    "Hidden singles captured",
)
_CONTEXT_COLUMNS = ("n_customers", "tree_canopy_pct", "trim_overdue_yrs", "share_poles_over_60")


# ---------------------------------------------------------------------------
# model choice and dates
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# the "why" of a circuit
# ---------------------------------------------------------------------------


def _number(value: Any) -> float | None:
    """A finite float, or None for missing, non-numeric and infinite values."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _count_fact(n: float, noun: str, window_days: int) -> str:
    count = round(n)
    return f"{count} AMI {noun}{'' if count == 1 else 's'} in {window_days} d"


def _facts(row: Mapping[str, Any], window_days: int) -> list[tuple[str, str]]:
    """(topic, text) for every notable fact in ``row``, in reading order."""
    facts: list[tuple[str, str]] = []
    trim = _number(row.get("trim_overdue_yrs"))
    if trim is not None and trim > TRIM_OVERDUE_MIN_YRS:
        facts.append((_TOPICS["trim"], f"trim {trim:.1f} yrs overdue"))
    canopy = _number(row.get("tree_canopy_pct"))
    if canopy is not None and canopy >= CANOPY_MIN_SHARE:
        facts.append((_TOPICS["canopy"], f"{canopy:.0%} canopy"))
    gust = _number(row.get("gust_mph"))
    if gust is not None and gust >= GUST_MIN_MPH:
        facts.append((_TOPICS["gust"], f"{gust:.0f} mph gusts forecast"))
    poles = _number(row.get("share_poles_over_60"))
    if poles is not None and poles >= OLD_POLES_MIN_SHARE:
        facts.append((_TOPICS["poles"], f"{poles:.0%} of poles over 60 yrs"))
    sags = _number(row.get("ami_sags"))
    if sags is not None and sags >= AMI_SAGS_MIN:
        facts.append((_TOPICS["sags"], _count_fact(sags, "sag", window_days)))
    sigs = _number(row.get("ami_signatures"))
    if sigs is not None and sigs >= AMI_SIGNATURES_MIN:
        facts.append((_TOPICS["signatures"], _count_fact(sigs, "fault signature", window_days)))
    return facts


def driver_phrase(text: str) -> str:
    """A SHAP driver as plain words: phrases pass through, raw feature names are prettified."""
    return text if " " in text else pretty_feature(text)


def why_text(row: Mapping[str, Any], window_days: int = DEFAULT_AMI_WINDOW_DAYS) -> str:
    """Plain-language reason a circuit is on the list.

    Condition and forecast facts come first, each only when notable (trim overdue, canopy at or
    above :data:`CANOPY_MIN_SHARE`, gusts at or above :data:`GUST_MIN_MPH`, old poles, AMI sags and
    fault signatures in the ``window_days`` window), then the model's SHAP driver phrases that
    say something the facts did not. Example: "trim 1.8 yrs overdue · 64% canopy · 47 mph gusts
    forecast · 3 AMI sags in 7 d". ``row`` may lack any key; missing values are skipped.
    """
    facts = _facts(row, window_days)
    covered = [topic for topic, _ in facts]
    parts = [text for _, text in facts]
    for col in DRIVER_COLUMNS:
        raw = row.get(col)
        if not isinstance(raw, str) or not raw.strip():
            continue
        phrase = driver_phrase(raw.strip())
        if any(topic in phrase.lower() for topic in covered):
            continue
        parts.append(phrase)
    return WHY_SEPARATOR.join(parts) if parts else NO_WHY


def gust_by_county(county_day: pd.DataFrame) -> pd.Series:
    """County FIPS -> forecast gust (mph); empty when the day table has no gust column."""
    for col in GUST_COLUMNS:
        if col in county_day.columns:
            return pd.Series(
                pd.to_numeric(county_day[col], errors="coerce").to_numpy(),
                index=county_day["county_fips"].to_numpy(),
            )
    return pd.Series(dtype=float)


def ami_window_counts(ami: pd.DataFrame, day: Any, lag_days: int, window_days: int) -> pd.DataFrame:
    """Sags and fault signatures per AMI circuit in the window that ends ``lag_days`` before D.

    Never reads a meter day after D - ``lag_days`` (the data that exists when the forecast is
    issued). Columns: circuit_id, ami_sags, ami_signatures.
    """
    end = pd.Timestamp(day).normalize() - pd.Timedelta(days=lag_days)
    start = end - pd.Timedelta(days=window_days - 1)
    window = ami.loc[(ami["date"] >= start) & (ami["date"] <= end)]
    sums = window.groupby("circuit_id")[["sag_count", "incipient_signature_count"]].sum(min_count=1)
    return (
        sums.rename(
            columns={"sag_count": "ami_sags", "incipient_signature_count": "ami_signatures"}
        )
        .reset_index()
        .astype({"circuit_id": "object"})
    )


def with_context(
    rows: pd.DataFrame,
    condition: pd.DataFrame,
    county_day: pd.DataFrame,
    ami_counts: pd.DataFrame,
    window_days: int = DEFAULT_AMI_WINDOW_DAYS,
) -> pd.DataFrame:
    """``rows`` (one per circuit) plus customers, condition, county gust, AMI counts and ``why``.

    ``condition`` is :func:`outage.ui.data.condition_asof`; columns ``rows`` already has are kept.
    """
    wanted = ["circuit_id", *(c for c in _CONTEXT_COLUMNS if c not in rows.columns)]
    out = rows.merge(condition[wanted], on="circuit_id", how="left")
    out["gust_mph"] = out["county_fips"].map(gust_by_county(county_day)).astype(float)
    out = out.merge(ami_counts, on="circuit_id", how="left")
    out["why"] = [why_text(rec, window_days) for rec in out.to_dict("records")]
    return out


# ---------------------------------------------------------------------------
# work areas and sweep lists
# ---------------------------------------------------------------------------


def work_point_frame(county_day: pd.DataFrame) -> pd.DataFrame:
    """County day-ahead probabilities, renamed to the ``p_outage`` column ``work_areas`` reads."""
    return county_day.rename(columns={"p_day_ahead": "p_outage"})[["county_fips", "p_outage"]]


def day_sweep(
    frame: pd.DataFrame,
    circuits: pd.DataFrame,
    county_day: pd.DataFrame,
    *,
    storm_threshold: float,
    risk_threshold: float,
    radius_miles: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(work points, ranked sweep list) for one day: the settings rules, one place for all pages."""
    work = work_areas(work_point_frame(county_day), circuits, storm_threshold)
    return work, sweep_list(frame, circuits, work, risk_threshold, radius_miles)


def assign_areas(sweep: pd.DataFrame, circuits: pd.DataFrame, work: pd.DataFrame) -> pd.Series:
    """The work-area county each swept circuit belongs to.

    A circuit inside a work-area county belongs to it; any other circuit belongs to the county
    of the nearest work point.
    """
    if sweep.empty:
        return pd.Series(dtype="object", index=sweep.index)
    own = sweep["county_fips"].to_numpy(dtype=object)
    inside = np.isin(own, work["county_fips"].to_numpy(dtype=object))
    where = sweep[["circuit_id"]].merge(circuits[["circuit_id", "lat", "lon"]], on="circuit_id")
    dist = haversine_miles(
        where["lat"].to_numpy()[:, None],
        where["lon"].to_numpy()[:, None],
        work["lat"].to_numpy()[None, :],
        work["lon"].to_numpy()[None, :],
    )
    nearest = work["county_fips"].to_numpy(dtype=object)[dist.argmin(axis=1)]
    return pd.Series(np.where(inside, own, nearest), index=sweep.index, dtype="object")


def area_summary(
    county_day: pd.DataFrame,
    sweep: pd.DataFrame,
    storm_threshold: float,
    territory: Iterable[str] | None = None,
) -> pd.DataFrame:
    """One row per work-area county, ranked by expected singles then outage probability.

    Columns: county_fips, p_outage, customer_hours_pred, circuits, expected_singles. ``sweep``
    needs the ``work_area`` column from :func:`assign_areas`. With ``territory`` (the counties
    that have circuits), counties outside the service territory are left out: no crew of this
    utility works there, so they are not work areas.
    """
    in_area = county_day["p_day_ahead"] >= storm_threshold
    if territory is not None:
        in_area &= county_day["county_fips"].isin(set(territory))
    areas = county_day.loc[in_area, ["county_fips", "p_day_ahead", "customer_hours_pred"]].rename(
        columns={"p_day_ahead": "p_outage"}
    )
    totals = sweep.groupby("work_area")["expected_singles"].agg(["size", "sum"])
    totals.columns = ["circuits", "expected_singles"]
    out = areas.merge(totals, left_on="county_fips", right_index=True, how="left")
    out[["circuits", "expected_singles"]] = out[["circuits", "expected_singles"]].fillna(0.0)
    out["circuits"] = out["circuits"].astype(int)
    return out.sort_values(
        ["expected_singles", "p_outage", "county_fips"], ascending=[False, False, True]
    ).reset_index(drop=True)


def area_table(summary: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    """Work areas as shown: county name, probability, customer-hours, circuits, expected singles."""
    return pd.DataFrame(
        {
            "Work area": summary["county_fips"].map(names).fillna(summary["county_fips"]),
            "Chance of an outage day": summary["p_outage"].map(fmt_prob),
            "Expected customer-hours out": summary["customer_hours_pred"].map(fmt_int),
            "Circuits to sweep": summary["circuits"].map(fmt_int),
            "Expected singles": summary["expected_singles"].map(lambda x: fmt_ratio(x, 1)),
        },
        columns=list(AREA_COLUMNS),
    ).reset_index(drop=True)


def sweep_frame(sweep: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    """Numeric sweep list for display and CSV: one row per circuit, ranked within its work area.

    ``sweep`` needs ``work_area``, ``why`` and ``n_customers`` (see :func:`with_context`).
    """
    if sweep.empty:
        return pd.DataFrame(columns=list(EXPORT_COLUMNS))
    ordered = sweep.sort_values(["work_area", "rank"], kind="stable")
    rank = ordered.groupby("work_area").cumcount() + 1
    return pd.DataFrame(
        {
            "Work area": ordered["work_area"].map(names).fillna(ordered["work_area"]),
            "Rank": rank.astype(int),
            "Circuit": ordered["circuit_id"],
            "County": ordered["county_fips"].map(names).fillna(ordered["county_fips"]),
            "Customers": ordered["n_customers"],
            "Risk": ordered["risk"].round(4),
            "Expected singles": ordered["expected_singles"].round(4),
            "Miles to work area": ordered["distance_mi"].round(1),
            "Why": ordered["why"],
        },
        columns=list(EXPORT_COLUMNS),
    ).reset_index(drop=True)


def sweep_table(frame: pd.DataFrame) -> pd.DataFrame:
    """:func:`sweep_frame` as shown for one work area: percentages and short numbers."""
    shown = frame.drop(columns="Work area")
    return pd.DataFrame(
        {
            "Rank": shown["Rank"],
            "Circuit": shown["Circuit"],
            "County": shown["County"],
            "Customers": shown["Customers"].map(fmt_int),
            "Risk": shown["Risk"].map(fmt_prob),
            "Expected singles": shown["Expected singles"].map(fmt_ratio),
            "Miles to work area": shown["Miles to work area"].map(lambda x: fmt_ratio(x, 1)),
            "Why": shown["Why"],
        },
        columns=list(SWEEP_COLUMNS),
    ).reset_index(drop=True)


def cost_argument(entered: float, placeholder: float) -> float | None:
    """What ``avoided_trips`` should get: None (the placeholder) when the input is unchanged."""
    return None if entered == placeholder else float(entered)


def map_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy of a circuit day with missing risk read as 0 and missing drivers as "" for the map."""
    out = frame.copy()
    out["risk"] = out["risk"].fillna(0.0)
    for col in DRIVER_COLUMNS:
        out[col] = out[col].fillna("")
    return out


# ---------------------------------------------------------------------------
# backtest
# ---------------------------------------------------------------------------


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


def backtest_line(sweep_daily: pd.DataFrame, model: str) -> str:
    """One line on how sweeps like this did, e.g. "In 2024–25, sweeps like this covered 62% ...".

    Empty text when the table has no rows for ``model`` or no singles.
    """
    block = sweep_daily.loc[sweep_daily["model"] == model]
    singles = float(block["singles"].sum())
    if block.empty or not singles:
        return ""
    years = pd.to_datetime(block["date"]).dt.year
    first, last = int(years.min()), int(years.max())
    span = f"{first}" if first == last else f"{first}–{str(last)[2:]}"
    text = (
        f"In {span}, sweeps like this ({MODEL_NAMES[model]}) covered "
        f"{fmt_pct(float(block['captured'].sum()) / singles)} of singles"
    )
    hidden = float(block["hidden_singles"].sum())
    if hidden:
        text += f" and {fmt_pct(float(block['hidden_captured'].sum()) / hidden)} of the hidden ones"
    return text + "."


def actual_line(frame: pd.DataFrame, sweep: pd.DataFrame, day: dt.date) -> str:
    """What happened on a backtest day: singles, circuits, and how many the sweep list covered."""
    singles = frame["n_singles"].fillna(0)
    on_list = frame["circuit_id"].isin(sweep["circuit_id"])
    return (
        f"What actually happened on {day:%b %d, %Y} (synthetic): {fmt_int(singles.sum())} singles "
        f"on {fmt_int((singles > 0).sum())} circuits; {fmt_int(singles[on_list].sum())} of them "
        f"were on the sweep list."
    )


# ---------------------------------------------------------------------------
# cached table access (shared with Home)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def circuit_days(stamp: int) -> list[dt.date]:
    """Every day with circuit risk rows, once per data build (the risk table is large)."""
    return risk_dates(ui_data.load_table("app_circuit_risk"))


@st.cache_data(show_spinner=False)
def circuit_frame(day: dt.date, model: str, stamp: int) -> pd.DataFrame:
    """:func:`outage.ui.data.circuit_day`, cached per day, model and data build."""
    return ui_data.circuit_day(day, model)


@st.cache_data(show_spinner=False)
def county_frame(day: dt.date, stamp: int) -> pd.DataFrame:
    """:func:`outage.ui.data.day_predictions`, cached per day and data build."""
    return ui_data.day_predictions(day)


@st.cache_data(show_spinner=False)
def condition_frame(day: dt.date, stamp: int) -> pd.DataFrame:
    """:func:`outage.ui.data.condition_asof`, cached per day and data build."""
    return ui_data.condition_asof(day)


@st.cache_data(show_spinner=False)
def ami_counts_frame(day: dt.date, lag_days: int, window_days: int, stamp: int) -> pd.DataFrame:
    """:func:`ami_window_counts` on the app AMI table, cached per day and data build."""
    return ami_window_counts(ui_data.load_table("app_ami"), day, lag_days, window_days)


def ami_settings() -> dict[str, Any]:
    """The ``app.ami_alerts`` settings (lag, window and alert thresholds)."""
    return dict(common.app_config().get("app.ami_alerts"))


def sweep_settings() -> dict[str, float]:
    """Storm threshold, circuit risk threshold, radius and placeholder cost from settings."""
    cfg = common.app_config()
    risk = float(cfg.get("sweep.risk_threshold"))
    return {
        "storm_threshold": float(cfg.get("sweep.storm_threshold", risk)),
        "risk_threshold": risk,
        "radius_miles": float(cfg.get("sweep.radius_miles")),
        "cost": float(cfg.get("sweep.default_cost_per_truck_roll")),
    }


# ---------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------


def _model_controls() -> tuple[str, str]:
    left, right = st.columns(2)
    with left:
        model_label = st.radio("Model", list(MODEL_LABELS), horizontal=True, key="crew_model")
    with right:
        coverage_label = st.radio(
            "AMI coverage",
            list(COVERAGE_LABELS),
            index=len(COVERAGE_LABELS) - 1,
            horizontal=True,
            key="crew_coverage",
            disabled=model_label == MODEL_M4,
        )
    if model_label == MODEL_M4:
        st.caption("M4 uses no AMI signals, so AMI coverage does not apply.")
    elif coverage_label == "0%":
        st.caption("0% AMI coverage uses the same model as M4.")
    return model_label, coverage_label


def _sweep_controls(settings: dict[str, float]) -> tuple[float, float, float]:
    c1, c2, c3 = st.columns(3)
    threshold = c1.slider(
        "Minimum circuit risk", 0.0, 1.0, settings["risk_threshold"], 0.01, key="crew_risk"
    )
    radius = c2.slider(
        "Search radius (miles)", 1.0, 25.0, settings["radius_miles"], 0.5, key="crew_radius"
    )
    cost = c3.number_input(
        "Cost per return truck roll ($)",
        min_value=0.0,
        value=settings["cost"],
        step=25.0,
        key="crew_cost",
    )
    st.caption(COST_PLACEHOLDER_NOTE)
    return threshold, radius, cost


def _area_lists(frame: pd.DataFrame, summary: pd.DataFrame, names: dict[str, str]) -> None:
    """One expander per work area (the top ones) with its sweep list and CSV download."""
    for fips in summary["county_fips"].head(MAX_AREA_LISTS):
        name = names.get(fips, fips)
        area = frame.loc[frame["Work area"] == name]
        label = f"{name}: {len(area)} circuits to sweep"
        with st.expander(label, expanded=fips == summary["county_fips"].iloc[0]):
            if area.empty:
                st.caption("No circuit meets the risk and distance rules for this work area.")
                continue
            st.dataframe(sweep_table(area), hide_index=True, width="stretch")
            st.download_button(
                f"Download {name} sweep list (CSV)",
                area.to_csv(index=False),
                file_name=f"sweep_{fips}.csv",
                mime="text/csv",
                key=f"dl_{fips}",
            )
    if len(summary) > MAX_AREA_LISTS:
        st.caption(
            f"{len(summary) - MAX_AREA_LISTS} more work areas are in the all-areas CSV below."
        )


def _content() -> None:
    st.title("Crew Plan")
    style = common.map_style()
    common.synthetic_banner()
    stamp = common.data_stamp()
    days = circuit_days(stamp)
    if not days:
        common.not_available("Circuit risk")
        return

    day = common.issue_date(days, "crew")
    model_label, coverage_label = _model_controls()
    model = model_key(model_label, coverage_label)
    settings = sweep_settings()
    threshold, radius, cost = _sweep_controls(settings)

    circuits = ui_data.load_table("app_circuits")
    names = ui_data.county_names()
    frame = circuit_frame(day, model, stamp)
    county_day = county_frame(day, stamp)
    ami = ami_settings()
    work, sweep = day_sweep(
        frame,
        circuits,
        county_day,
        storm_threshold=settings["storm_threshold"],
        risk_threshold=threshold,
        radius_miles=radius,
    )
    sweep = sweep.assign(work_area=assign_areas(sweep, circuits, work))
    counts = ami_counts_frame(day, int(ami["lag_days"]), int(ami["window_days"]), stamp)
    sweep = with_context(
        sweep, condition_frame(day, stamp), county_day, counts, int(ami["window_days"])
    )
    summary = area_summary(
        county_day, sweep, settings["storm_threshold"], territory=circuits["county_fips"]
    )
    avoided = avoided_trips(
        sweep,
        cost_per_truck_roll=cost_argument(cost, settings["cost"]),
        placeholder_cost=settings["cost"],
    )

    kpis = st.columns(4)
    with kpis[0]:
        common.kpi(
            "Work areas",
            fmt_int(len(summary)),
            f"DTE counties with a {fmt_pct(settings['storm_threshold'])}+ chance of outages",
        )
    with kpis[1]:
        common.kpi(
            "Circuits in the sweep",
            fmt_int(avoided["circuits_swept"]),
            f"within {radius:g} miles of a work area",
        )
    with kpis[2]:
        common.kpi(
            "Expected avoided trips",
            fmt_ratio(avoided["expected_avoided_trips"], 1),
            "return trips avoided if every circuit is swept",
        )
    with kpis[3]:
        common.kpi(
            "Estimated savings",
            fmt_money(avoided["estimated_savings"]),
            "placeholder cost" if avoided["cost_is_placeholder"] else "your cost per truck roll",
        )
    st.caption(f"{avoided['note']} {REAL_DATA_NOTE}")

    st.subheader("Work areas, ranked by expected work")
    if summary.empty:
        st.info(
            "No county in the DTE territory reaches the storm threshold on this day, "
            "so there is nothing to sweep."
        )
    else:
        st.dataframe(area_table(summary, names), hide_index=True, width="stretch")
        export = sweep_frame(sweep, names)
        st.subheader("Sweep list by work area")
        _area_lists(export, summary, names)
        st.download_button(
            "Download all work areas (CSV)",
            export.to_csv(index=False),
            file_name=f"sweep_all_{day:%Y%m%d}.csv",
            mime="text/csv",
            key="dl_all",
        )
        st.caption(actual_line(frame, sweep, day))

    st.plotly_chart(
        maps.circuit_risk_map(map_frame(frame), map_style=style, geojson=ui_data.load_geojson()),
        width="stretch",
    )

    st.subheader("How sweeps like this did")
    sweep_daily = ui_data.load_table("app_sweep_daily")
    line = backtest_line(sweep_daily, model)
    if line:
        st.markdown(f"**{line}**")
    summary_table = backtest_table(sweep_daily)
    if summary_table.empty:
        common.not_available("Sweep backtest")
    else:
        with st.expander("Backtest by model"):
            st.dataframe(summary_table, hide_index=True, width="stretch")
    st.caption(AMI_UPLIFT_CAVEAT)


def render() -> None:
    """Draw the Crew Plan page (stops with a notice when the app tables are missing)."""
    common.no_data_stop()
    _content()
    common.footer()
