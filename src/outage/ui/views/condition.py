"""Circuit Condition (SYNTHETIC records, REAL canopy): where to act before the weather.

Two rankings, the two hotspot actions of decision 3 in ``docs/PLANNER_NEEDS.md``:

* Vegetation: overdue trims, dense canopy and tomorrow's wind line up. The action is a hot-spot
  trim or a patrol.
* Equipment: many aged poles, transformers, porcelain cutouts or old arresters. The action is an
  inspection or a targeted replacement, not same-day dispatch.

Trims, equipment ages and replacements are SYNTHETIC. Tree canopy is REAL (NLCD 2018) where the
circuit's ``canopy_source`` says so. The score functions below are pure and named by their
constants.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from outage.ui import data as ui_data
from outage.ui import maps
from outage.ui.format import PALETTE, fmt_int, fmt_ratio, style_figure
from outage.ui.views import common

# Wind factor: the county's day-ahead max gust, scaled from GUST_FLOOR_MPH (0) to GUST_FULL_MPH (1).
GUST_COLUMN = "fc1_gust_max_mph"
GUST_FLOOR_MPH = 25.0
GUST_FULL_MPH = 50.0
# The factor for a circuit with no gust, or on a day outside the leaf-on season.
BASE_WIND_FACTOR = 0.5
# tree_canopy_pct is a share (0-1) in the app table, as in processed/circuits.parquet.
CANOPY_FULL = 1.0
DEFAULT_LEAF_ON_MONTHS = (5, 6, 7, 8, 9, 10)

# Equipment score: (value that reads as 1, weight) per component. Components are summed with their
# weights; a component that is missing on a circuit drops out and the others are rescaled.
EQUIPMENT_COMPONENTS: dict[str, tuple[float, float]] = {
    "pole_age_p90": (80.0, 0.25),
    "share_poles_over_60": (1.0, 0.25),
    "porcelain_cutout_share": (1.0, 0.20),
    "sic_arrester_share": (1.0, 0.15),
    "transformer_age_mean": (50.0, 0.15),
}

# Trim backlog buckets, by years past the trim cycle (the bins are right-closed).
TRIM_BUCKETS = ("On cycle", "Up to 1 yr overdue", "1 to 2 yrs overdue", "Over 2 yrs overdue")
TRIM_EDGES = (-np.inf, 0.0, 1.0, 2.0, np.inf)

VEGETATION_COLUMNS = (
    "Rank",
    "Circuit",
    "County",
    "Canopy (%)",
    "Canopy source",
    "Years since trim",
    "Overdue (yrs)",
    "Regrowth index",
    "Forecast gust (mph)",
    "Score",
)
EQUIPMENT_COLUMNS = (
    "Rank",
    "Circuit",
    "County",
    "Customers",
    "Pole age, 90th pct (yrs)",
    "Poles over 60 yrs (%)",
    "Porcelain cutouts (%)",
    "SIC arresters (%)",
    "Transformer age (yrs)",
    "Score",
)
TRIM_COLUMNS = ("Overdue", "Circuits", "Miles")

DATA_NOTE = (
    "Tree canopy is REAL: NLCD 2018 where a circuit's canopy source says so. Trims, equipment "
    "ages and replacements are SYNTHETIC."
)
GUST_MISSING_NOTE = (
    "The county's day-ahead max gust is not in the app tables yet. Every circuit uses the base "
    "wind factor, so the vegetation score is regrowth times canopy only. The ranking is unchanged."
)
VEG_HOVER = {
    "lat": False,
    "lon": False,
    "county": True,
    "n_customers": ":,",
    "veg_score": ":.2f",
    "veg_encroach_est": ":.2f",
    "tree_canopy_pct": ":.0%",
    "trim_overdue_yrs": ":.1f",
    "gust_mph": ":.0f",
}
VEG_LABELS = {
    "veg_score": "Vegetation risk",
    "n_customers": "Customers",
    "veg_encroach_est": "Regrowth index",
    "tree_canopy_pct": "Canopy",
    "trim_overdue_yrs": "Overdue (yrs)",
    "gust_mph": "Forecast gust (mph)",
}
EQUIP_HOVER = {
    "lat": False,
    "lon": False,
    "county": True,
    "n_customers": ":,",
    "equip_score": ":.2f",
    "pole_age_p90": ":.0f",
    "share_poles_over_60": ":.0%",
    "porcelain_cutout_share": ":.0%",
    "sic_arrester_share": ":.0%",
    "transformer_age_mean": ":.0f",
}
EQUIP_LABELS = {
    "equip_score": "Equipment risk",
    "n_customers": "Customers",
    "pole_age_p90": "Pole age, 90th pct (yrs)",
    "share_poles_over_60": "Poles over 60 yrs",
    "porcelain_cutout_share": "Porcelain cutouts",
    "sic_arrester_share": "SIC arresters",
    "transformer_age_mean": "Transformer age (yrs)",
}


# ---------------------------------------------------------------------------
# Scores (pure)
# ---------------------------------------------------------------------------


def wind_factor(gust_mph: pd.Series, leaf_on: bool) -> pd.Series:
    """Wind multiplier for the vegetation score, between BASE_WIND_FACTOR and 1.

    The gust is scaled linearly from GUST_FLOOR_MPH (0) to GUST_FULL_MPH (1) and clipped to that
    range. It counts only in the leaf-on season, when branches carry leaves and a gust can push
    them into a line. Outside the season, or with no forecast gust, every circuit gets
    BASE_WIND_FACTOR.
    """
    scaled = (
        ((gust_mph - GUST_FLOOR_MPH) / (GUST_FULL_MPH - GUST_FLOOR_MPH)).clip(0.0, 1.0).fillna(0.0)
    )
    return BASE_WIND_FACTOR + (1.0 - BASE_WIND_FACTOR) * scaled * float(leaf_on)


def vegetation_score(
    veg_encroach: pd.Series, tree_canopy_pct: pd.Series, wind: pd.Series
) -> pd.Series:
    """Vegetation risk, 0 to 1: regrowth index times canopy share times wind factor.

    ``veg_encroach`` is the regrowth index (0 to 1, 1 = contact), ``tree_canopy_pct`` is the canopy
    share (0 to 1), and ``wind`` comes from :func:`wind_factor`. A circuit with no regrowth
    index or no canopy value is NaN and ranks last.
    """
    canopy = (tree_canopy_pct / CANOPY_FULL).clip(0.0, 1.0)
    return veg_encroach.clip(0.0, 1.0) * canopy * wind


def equipment_score(frame: pd.DataFrame) -> pd.Series:
    """Aged-equipment risk, 0 to 1: a weighted mean of the components in EQUIPMENT_COMPONENTS.

    Each component is its value divided by its cap, clipped to 0 to 1. A missing component (no
    asset of that type on the circuit) leaves the sum and its weight out, so the rest are rescaled.
    A circuit with no equipment at all is NaN.
    """
    total = pd.Series(0.0, index=frame.index)
    weight_sum = pd.Series(0.0, index=frame.index)
    for column, (cap, weight) in EQUIPMENT_COMPONENTS.items():
        part = (frame[column] / cap).clip(0.0, 1.0)
        total = total + part.fillna(0.0) * weight
        weight_sum = weight_sum + part.notna() * weight
    return (total / weight_sum).where(weight_sum > 0)


def overdue_bucket(overdue_yrs: pd.Series) -> pd.Series:
    """Trim bucket of each circuit (NaN when it has no cycle trim on record)."""
    return pd.cut(overdue_yrs, bins=TRIM_EDGES, labels=TRIM_BUCKETS)


def leaf_on(day: dt.date, months: Sequence[int]) -> bool:
    """True when ``day`` falls in one of the leaf-on months (``features.leaf_on_months``)."""
    return pd.Timestamp(day).month in set(months)


def forecast_gusts(daily: pd.DataFrame) -> pd.Series:
    """County -> day-ahead max gust (mph) for one day's county rows.

    Empty when the table does not carry the gust (the app's county table does not yet). A county
    with no value maps to NaN.
    """
    if GUST_COLUMN not in daily.columns:
        return pd.Series(dtype=float)
    return daily.set_index("county_fips")[GUST_COLUMN].astype(float)


def forecast_days(daily: pd.DataFrame) -> list[dt.date]:
    """Sorted distinct forecast days in the county table (the days a page can open on)."""
    return sorted({pd.Timestamp(d).date() for d in daily["date"].unique()})


# ---------------------------------------------------------------------------
# Frames and tables
# ---------------------------------------------------------------------------


def _county_label(frame: pd.DataFrame, names: Mapping[str, str]) -> pd.Series:
    """County name, or its FIPS code when the name is unknown."""
    return frame["county_fips"].map(names).fillna(frame["county_fips"])


def vegetation_frame(
    condition: pd.DataFrame,
    gusts: pd.Series,
    *,
    leaf_on: bool,
    names: Mapping[str, str],
) -> pd.DataFrame:
    """Condition rows with county name, forecast gust, wind factor and vegetation score."""
    out = condition.copy()
    out["county"] = _county_label(out, names)
    out["gust_mph"] = out["county_fips"].map(gusts).astype(float)
    out["wind_factor"] = wind_factor(out["gust_mph"], leaf_on)
    out["veg_score"] = vegetation_score(
        out["veg_encroach_est"], out["tree_canopy_pct"], out["wind_factor"]
    )
    return out


def equipment_frame(condition: pd.DataFrame, names: Mapping[str, str]) -> pd.DataFrame:
    """Condition rows with county name and equipment score."""
    out = condition.copy()
    out["county"] = _county_label(out, names)
    out["equip_score"] = equipment_score(out)
    return out


def ranked(frame: pd.DataFrame, score: str) -> pd.DataFrame:
    """Rows highest score first, circuit id on a tie; circuits with no score come last."""
    return frame.sort_values(
        [score, "circuit_id"], ascending=[False, True], na_position="last"
    ).reset_index(drop=True)


def _rank(scores: pd.Series) -> pd.Series:
    """1, 2, 3 for the scored rows of an already ranked frame; missing after them."""
    scored = int(scores.notna().sum())
    values = [*range(1, scored + 1), *([None] * (len(scores) - scored))]
    return pd.Series(values, index=scores.index, dtype="Int64")


def _round(values: pd.Series, digits: int) -> pd.Series:
    """Rounded in float64, so float32 columns do not show their binary noise (34.299999)."""
    return values.astype("float64").round(digits)


def _whole(values: pd.Series) -> pd.Series:
    return _round(values, 0).astype("Int64")


def vegetation_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Ranked vegetation list, one row per circuit. Numbers are rounded; blanks are missing."""
    ordered = ranked(frame, "veg_score")
    return pd.DataFrame(
        {
            "Rank": _rank(ordered["veg_score"]),
            "Circuit": ordered["circuit_id"],
            "County": ordered["county"],
            "Canopy (%)": _whole(100.0 * ordered["tree_canopy_pct"]),
            "Canopy source": ordered["canopy_source"].fillna(""),
            "Years since trim": _round(ordered["years_since_trim"], 1),
            "Overdue (yrs)": _round(ordered["trim_overdue_yrs"], 1),
            "Regrowth index": _round(ordered["veg_encroach_est"], 2),
            "Forecast gust (mph)": _whole(ordered["gust_mph"]),
            "Score": _round(ordered["veg_score"], 2),
        },
        columns=list(VEGETATION_COLUMNS),
    )


def equipment_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Ranked equipment list, one row per circuit. Shares are shown in percent."""
    ordered = ranked(frame, "equip_score")
    return pd.DataFrame(
        {
            "Rank": _rank(ordered["equip_score"]),
            "Circuit": ordered["circuit_id"],
            "County": ordered["county"],
            "Customers": _whole(ordered["n_customers"]),
            "Pole age, 90th pct (yrs)": _whole(ordered["pole_age_p90"]),
            "Poles over 60 yrs (%)": _whole(ordered["share_poles_over_60"] * 100),
            "Porcelain cutouts (%)": _whole(ordered["porcelain_cutout_share"] * 100),
            "SIC arresters (%)": _whole(ordered["sic_arrester_share"] * 100),
            "Transformer age (yrs)": _round(ordered["transformer_age_mean"], 1),
            "Score": _round(ordered["equip_score"], 2),
        },
        columns=list(EQUIPMENT_COLUMNS),
    )


def trim_summary(frame: pd.DataFrame) -> dict[str, float | int | None]:
    """Backlog headline numbers.

    A circuit is overdue when its years past the trim cycle are above zero. Circuits with no
    cycle trim on record (NaN) are not counted. Miles come from ``length_mi``.
    """
    overdue_yrs = frame["trim_overdue_yrs"]
    known = overdue_yrs.notna()
    overdue = overdue_yrs > 0
    miles = frame["length_mi"].fillna(0.0)
    return {
        "known": int(known.sum()),
        "overdue": int(overdue.sum()),
        "overdue_miles": float(miles[overdue].sum()),
        "total_miles": float(miles.sum()),
        "median_overdue_yrs": float(overdue_yrs[overdue].median()) if overdue.any() else None,
    }


def trim_cards(summary: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """(label, value, sub) for the three trim-backlog cards, values already formatted."""
    return [
        (
            "Circuits overdue",
            fmt_int(summary["overdue"]),
            f"of {fmt_int(summary['known'])} with a cycle trim on record",
        ),
        (
            "Overdue miles",
            fmt_int(summary["overdue_miles"]),
            f"of {fmt_int(summary['total_miles'])} circuit miles",
        ),
        (
            "Median time overdue",
            fmt_ratio(summary["median_overdue_yrs"], 1),
            "years past the trim cycle, overdue circuits only",
        ),
    ]


def trim_distribution(frame: pd.DataFrame) -> pd.DataFrame:
    """Circuits and miles per overdue bucket, in bucket order (empty buckets show zero)."""
    buckets = pd.DataFrame(
        {"Overdue": overdue_bucket(frame["trim_overdue_yrs"]), "Miles": frame["length_mi"]}
    )
    grouped = buckets.groupby("Overdue", observed=False).agg(
        Circuits=("Miles", "size"), Miles=("Miles", "sum")
    )
    table = grouped.reindex(list(TRIM_BUCKETS)).fillna({"Circuits": 0, "Miles": 0.0})
    table["Circuits"] = table["Circuits"].astype(int)
    table["Miles"] = _round(table["Miles"], 1)
    return table.reset_index()[list(TRIM_COLUMNS)]


def trim_figure(distribution: pd.DataFrame) -> go.Figure:
    """Bar chart of circuits per overdue bucket; hover shows the miles in each bucket."""
    fig = go.Figure(
        go.Bar(
            x=distribution["Overdue"].astype(str),
            y=distribution["Circuits"],
            marker_color=PALETTE["alert"],
            customdata=distribution["Miles"],
            hovertemplate="%{x}<br>%{y} circuits, %{customdata:,.0f} miles<extra></extra>",
        )
    )
    fig.update_yaxes(title_text="Circuits")
    fig.update_xaxes(title_text="Trim status against the trim cycle")
    return style_figure(fig, legend=False)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def leaf_months() -> Sequence[int]:
    """The leaf-on months from ``features.leaf_on_months`` (the same setting the models use)."""
    return list(common.app_config().get("features.leaf_on_months", DEFAULT_LEAF_ON_MONTHS))


@st.cache_data(show_spinner=False)
def _conditions(day: dt.date, stamp: int) -> pd.DataFrame:
    """Every circuit with its condition snapshot as of ``day``, once per data build."""
    return ui_data.condition_asof(day)


@st.cache_data(show_spinner=False)
def _county_rows(day: dt.date, stamp: int) -> pd.DataFrame:
    """The county table's rows for ``day`` (the forecast, and the gust when it is there)."""
    daily = ui_data.load_table("app_county_daily")
    return daily.loc[daily["date"] == pd.Timestamp(day)]


def _map_block(frame: pd.DataFrame, value: str, hover: dict, labels: dict, style: str, tick: str):
    """The score map for the circuits that have a score and a location, or a notice."""
    mapped = frame.dropna(subset=[value, "lat", "lon"])
    if mapped.empty:
        st.info("No circuit has a score and a location to map on this day.")
        return
    fig = maps.circuit_score_map(
        mapped,
        value_col=value,
        label=labels[value],
        hover_data=hover,
        labels=labels,
        tick_format=tick,
        map_style=style,
    )
    st.plotly_chart(fig, width="stretch")
    unscored = len(frame) - len(mapped)
    if unscored:
        st.caption(f"{unscored} circuits without a condition record are not drawn or ranked.")


def _vegetation(frame: pd.DataFrame, day: dt.date, style: str, leaf: bool, gust_known: bool):
    st.subheader("Vegetation: overdue trims under dense canopy, in wind")
    season = "in" if leaf else "outside"
    st.caption(
        "Score = regrowth index × canopy × wind factor, from 0 to 1. The wind factor uses the "
        "county's day-ahead max gust and counts only in the leaf-on season. This day falls "
        f"{season} the leaf-on season."
    )
    if not gust_known:
        st.info(GUST_MISSING_NOTE)
    _map_block(frame, "veg_score", VEG_HOVER, VEG_LABELS, style, ".1f")
    table = vegetation_table(frame)
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button(
        "Download vegetation list (CSV)",
        data=table.to_csv(index=False),
        file_name=f"circuit_vegetation_{day:%Y-%m-%d}.csv",
        mime="text/csv",
        key="condition_vegetation_csv",
    )


def _equipment(frame: pd.DataFrame, day: dt.date, style: str) -> None:
    st.subheader("Aged equipment: poles, transformers, cutouts and arresters")
    st.caption(
        "Score = weighted mean of five capped components, from 0 to 1: 90th-percentile pole age, "
        "share of poles over 60 years, porcelain cutouts, SIC arresters and mean transformer age. "
        "A component with no asset on the circuit is left out of its mean."
    )
    _map_block(frame, "equip_score", EQUIP_HOVER, EQUIP_LABELS, style, ".1f")
    table = equipment_table(frame)
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button(
        "Download equipment list (CSV)",
        data=table.to_csv(index=False),
        file_name=f"circuit_equipment_{day:%Y-%m-%d}.csv",
        mime="text/csv",
        key="condition_equipment_csv",
    )


def _trim(frame: pd.DataFrame, day: dt.date) -> None:
    st.subheader("Trim backlog")
    st.caption(
        "Overdue means the last cycle trim is more than the trim cycle ago. Circuits with no "
        "cycle trim on record are not counted. Trim records are SYNTHETIC."
    )
    summary = trim_summary(frame)
    for col, (label, value, sub) in zip(st.columns(3), trim_cards(summary), strict=True):
        with col:
            common.kpi(label, value, sub)
    distribution = trim_distribution(frame)
    st.plotly_chart(trim_figure(distribution), width="stretch")
    st.download_button(
        "Download trim backlog (CSV)",
        data=distribution.to_csv(index=False),
        file_name=f"circuit_trim_backlog_{day:%Y-%m-%d}.csv",
        mime="text/csv",
        key="condition_trim_csv",
    )


def _content() -> None:
    st.title("Circuit Condition")
    common.synthetic_banner()
    st.caption(DATA_NOTE)
    style = common.map_style()
    stamp = common.data_stamp()
    days = forecast_days(ui_data.load_table("app_county_daily"))
    if not days or ui_data.load_table("app_condition").empty:
        common.not_available("Circuit condition")
        return
    day = common.issue_date(days, "condition")
    condition = _conditions(day, stamp)
    if condition["condition_date"].isna().all():
        common.not_available("Circuit condition snapshot for this day")
        return
    gusts = forecast_gusts(_county_rows(day, stamp))
    names = ui_data.county_names()
    leaf = leaf_on(day, leaf_months())
    vegetation = vegetation_frame(condition, gusts, leaf_on=leaf, names=names)
    equipment = equipment_frame(condition, names)
    _vegetation(vegetation, day, style, leaf, bool(gusts.notna().any()))
    _equipment(equipment, day, style)
    _trim(condition, day)


def render() -> None:
    """Draw the Circuit Condition page (stops with a notice when the app tables are missing)."""
    common.no_data_stop()
    _content()
    common.footer()
