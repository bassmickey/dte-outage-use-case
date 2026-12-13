"""Map figures for the Streamlit UI (plotly, MapLibre basemaps, no token needed).

Every public function returns a ``plotly.graph_objects.Figure`` and never calls
Streamlit. Inputs are plain DataFrames / GeoJSON dicts prepared by ``ui/data.py``.

Circuit-level values are SYNTHETIC and AMI uplift is illustrative; the UI says so.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

MI_CENTER: dict[str, float] = {"lat": 43.6, "lon": -84.7}
MI_ZOOM: float = 5.4
DTE_CENTER: dict[str, float] = {"lat": 42.6, "lon": -83.3}
DTE_ZOOM: float = 7.6

# Low = dark blue/teal, high = yellow/orange/red (reads well on a dark background).
RISK_SCALE: list[list[Any]] = [
    [0.0, "#0B2545"],
    [0.25, "#13678A"],
    [0.5, "#1AA39A"],
    [0.7, "#F4D35E"],
    [0.85, "#F18F01"],
    [1.0, "#C73E1D"],
]

# Sequential scale for percent of customers out.
OUT_SCALE: list[list[Any]] = [
    [0.0, "#1F2937"],
    [0.05, "#1E3A8A"],
    [0.3, "#2563EB"],
    [0.6, "#F59E0B"],
    [1.0, "#EF4444"],
]

TEXT_COLOR = "#E5E7EB"
MUTED_COLOR = "#94A3B8"
CONTROL_BG = "#1F2937"
CONTROL_BORDER = "#334155"
ACCENT_COLOR = "#38BDF8"
OUTLINE_COLOR = "#64748B"
FRAME_DURATION_MS = 300
DEFAULT_STYLE = "carto-darkmatter"
DRIVER_COLUMNS = ("driver_1", "driver_2", "driver_3")


def resolve_map_style(
    preferred: str = "carto-darkmatter",
    fallback: str = "white-bg",
    tiles_ok: bool = True,
) -> str:
    """Return the preferred basemap style when tiles can be reached, else the fallback."""
    return preferred if tiles_ok else fallback


def outline_layer(geojson: dict) -> dict:
    """Return a MapLibre line layer that draws county outlines from ``geojson``."""
    return {
        "source": geojson,
        "type": "line",
        "color": OUTLINE_COLOR,
        "line": {"width": 0.8},
    }


def actual_outage_map(
    hourly: pd.DataFrame,
    geojson: dict,
    *,
    max_frames: int = 168,
    range_max: float | None = None,
    map_style: str = DEFAULT_STYLE,
) -> go.Figure:
    """Animated county choropleth of percent of customers out, one frame per hour.

    Frames are chronological and capped at ``max_frames``; when the cap cuts
    data, ``fig.layout.meta["truncated"]`` is True. The colour range is fixed
    so frames are comparable.
    """
    if hourly.empty:
        return _empty_figure("No outage data for this period", map_style=map_style)

    hours = sorted(hourly["ts_local"].unique())
    truncated = len(hours) > max_frames
    kept_hours = hours[:max_frames]
    frame_df = hourly.loc[hourly["ts_local"].isin(kept_hours)].copy()

    if range_max is None:
        p99 = frame_df["pct_out"].quantile(0.99)
        range_max = 1.0 if pd.isna(p99) else max(1.0, float(p99))

    # Built without shapes, which are then set on the displayed trace only: frames merge into it,
    # so repeating the GeoJSON in every frame would cost ~10 MB and seconds of validation.
    fig = px.choropleth_map(
        frame_df,
        geojson=None,
        locations="county_fips",
        featureidkey="properties.county_fips",
        color="pct_out",
        animation_frame="ts_local",
        category_orders={"ts_local": kept_hours},
        hover_name=_hover_name(frame_df),
        hover_data={
            "county_fips": False,
            "ts_local": True,
            "pct_out": ":.1f",
            "customers_out": ":,",
        },
        labels={"pct_out": "% customers out", "customers_out": "Customers out"},
        color_continuous_scale=OUT_SCALE,
        range_color=(0.0, float(range_max)),
        center=MI_CENTER,
        zoom=MI_ZOOM,
        map_style=map_style,
    )
    fig.data[0].geojson = geojson
    _style_animation(fig)
    _start_at_peak(fig, frame_df, kept_hours)
    _style_common(fig, map_style=map_style, geojson=geojson)
    fig.update_coloraxes(colorbar_title_text="% customers out", colorbar_ticksuffix="%")
    fig.update_layout(meta={"truncated": truncated})
    return fig


def _start_at_peak(fig: go.Figure, frame_df: pd.DataFrame, hours: list) -> None:
    """Show the hour with the most customers out first (slider and displayed trace)."""
    if len(fig.frames) < 2:
        return
    totals = frame_df.groupby("ts_local")["customers_out"].sum()
    if totals.empty or not (totals > 0).any():
        return
    peak = hours.index(totals.idxmax())
    fig.data[0].update(fig.frames[peak].data[0])
    fig.layout.sliders[0].active = peak


def predicted_risk_map(
    day: pd.DataFrame,
    geojson: dict,
    value_col: str,
    *,
    title: str = "",
    map_style: str = DEFAULT_STYLE,
) -> go.Figure:
    """Static county choropleth of predicted P(outage day) on a fixed 0-1 scale."""
    hover_data: dict[str, Any] = {"county_fips": False, value_col: ":.1%"}
    for col in DRIVER_COLUMNS:
        if col in day.columns:
            hover_data[col] = True

    fig = px.choropleth_map(
        day,
        geojson=geojson,
        locations="county_fips",
        featureidkey="properties.county_fips",
        color=value_col,
        hover_name=_hover_name(day),
        hover_data=hover_data,
        labels={value_col: "P(outage day)"},
        color_continuous_scale=RISK_SCALE,
        range_color=(0.0, 1.0),
        center=MI_CENTER,
        zoom=MI_ZOOM,
        map_style=map_style,
        title=title or None,
    )
    fig.update_coloraxes(colorbar_title_text="P(outage day)", colorbar_tickformat=".0%")
    _style_common(fig, map_style=map_style, geojson=geojson)
    return fig


def circuit_risk_map(
    circuits: pd.DataFrame,
    *,
    map_style: str = DEFAULT_STYLE,
    geojson: dict | None = None,
    size_max: int = 18,
) -> go.Figure:
    """Circuit points sized by customers and coloured by synthetic risk (0-1)."""
    return circuit_score_map(
        circuits,
        value_col="risk",
        label="Risk",
        hover_data={
            "lat": False,
            "lon": False,
            "risk": ":.1%",
            "n_customers": ":,",
            "driver_1": True,
        },
        labels={"n_customers": "Customers", "driver_1": "Main driver"},
        map_style=map_style,
        geojson=geojson,
        size_max=size_max,
    )


def circuit_score_map(
    circuits: pd.DataFrame,
    *,
    value_col: str,
    label: str,
    hover_data: dict[str, Any],
    labels: dict[str, str] | None = None,
    tick_format: str = ".0%",
    map_style: str = DEFAULT_STYLE,
    geojson: dict | None = None,
    size_max: int = 18,
) -> go.Figure:
    """Circuit points sized by customers and coloured by a 0-1 score in ``value_col``.

    ``hover_data`` names the columns shown on hover, each with a plotly format (``True`` shows the
    raw value, ``False`` hides it). Every column named there must be in ``circuits``. Rows with a
    missing ``value_col`` are not drawn, so the caller drops them first.
    """
    fig = px.scatter_map(
        circuits,
        lat="lat",
        lon="lon",
        color=value_col,
        size="n_customers",
        size_max=size_max,
        hover_name="circuit_id",
        hover_data=hover_data,
        labels={value_col: label, **(labels or {})},
        color_continuous_scale=RISK_SCALE,
        range_color=(0.0, 1.0),
        center=DTE_CENTER,
        zoom=DTE_ZOOM,
        map_style=map_style,
    )
    fig.update_coloraxes(colorbar_title_text=label, colorbar_tickformat=tick_format)
    _style_common(fig, map_style=map_style, geojson=geojson)
    return fig


def add_storm_reports(fig: go.Figure, reports: pd.DataFrame) -> go.Figure:
    """Overlay storm report points as a static 'Storm reports' trace.

    Returns ``fig`` unchanged when there are no reports. On an animated figure
    the trace is added to ``fig.data`` only, so frames leave it alone.
    """
    if reports.empty:
        return fig

    magnitude = ["n/a" if pd.isna(value) else f"{value:g}" for value in reports["magnitude"]]
    custom = np.column_stack(
        [
            reports["event_type"].astype(str).to_numpy(),
            reports["date"].astype(str).to_numpy(),
            np.array(magnitude, dtype=object),
        ]
    )

    if fig.frames:
        for frame in fig.frames:
            if frame.traces is None:
                frame.traces = list(range(len(frame.data)))

    fig.add_trace(
        go.Scattermap(
            name="Storm reports",
            lat=reports["lat"].astype(float).to_numpy(),
            lon=reports["lon"].astype(float).to_numpy(),
            mode="markers",
            marker={"size": 7, "color": "#FDE68A", "opacity": 0.9},
            customdata=custom,
            hovertemplate=(
                "%{customdata[0]}<br>%{customdata[1]}<br>Magnitude: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    return fig


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _hover_name(df: pd.DataFrame) -> str | None:
    return "county" if "county" in df.columns else None


def _empty_figure(message: str, *, map_style: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 16, "color": TEXT_COLOR},
    )
    fig.update_layout(xaxis={"visible": False}, yaxis={"visible": False})
    _style_common(fig, map_style=map_style, geojson=None)
    return fig


def _style_common(fig: go.Figure, *, map_style: str, geojson: dict | None) -> None:
    """Apply background, fonts, margins, height and the white-bg county outlines."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT_COLOR},
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        height=520,
        title_font_color=TEXT_COLOR,
        hoverlabel={"font": {"color": TEXT_COLOR}},
    )
    fig.update_coloraxes(
        colorbar_title_font_color=TEXT_COLOR,
        colorbar_tickfont_color=TEXT_COLOR,
    )
    if map_style == "white-bg":
        fig.update_traces(
            marker_line_color=OUTLINE_COLOR,
            marker_line_width=0.5,
            selector={"type": "choroplethmap"},
        )
        if geojson is not None:
            fig.update_layout(map_layers=[outline_layer(geojson)])


def _style_animation(fig: go.Figure) -> None:
    """Readable play button and slider on a dark background, 300 ms per frame."""
    for slider in fig.layout.sliders:
        slider.font.color = TEXT_COLOR
        slider.bgcolor = CONTROL_BG
        slider.bordercolor = CONTROL_BORDER
        slider.activebgcolor = ACCENT_COLOR
        slider.tickcolor = TEXT_COLOR
        slider.currentvalue.font.color = TEXT_COLOR
        slider.currentvalue.prefix = "Hour: "
        for step in slider.steps:
            step.args[1]["frame"]["duration"] = FRAME_DURATION_MS
            step.args[1]["transition"]["duration"] = 0
    for menu in fig.layout.updatemenus:
        menu.font.color = TEXT_COLOR
        menu.bgcolor = CONTROL_BG
        menu.bordercolor = CONTROL_BORDER
        for button in menu.buttons:
            button.args[1]["frame"]["duration"] = FRAME_DURATION_MS
            button.args[1]["transition"]["duration"] = 0
