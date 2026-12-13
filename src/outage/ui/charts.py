"""Plotly figures for the Streamlit pages.

Each function returns a ``go.Figure`` already passed through :func:`style_figure`. Empty input
gives a figure with a centred "No data" note and no traces. Nothing here imports Streamlit.

Synthetic-layer charts (circuit, single-outage and AMI) are illustrative; the pages carry the
banner from :mod:`outage.ui.format`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from outage.ui.format import PALETTE, fmt_int, fmt_pct, fmt_ratio, is_missing, style_figure

NO_DATA = "No data"

_FEATURE_TAGS: tuple[tuple[str, str], ...] = (
    ("fc1_", " (day-ahead)"),
    ("fc2_", " (two-day)"),
    ("obs_", " (observed)"),
    ("w_", ""),
)

_SKILL_SUB = "of the perfect-forecast gain kept with day-ahead forecasts (PR-AUC, vs climatology)"


def _empty(title: str = "") -> go.Figure:
    """Figure with a centred "No data" note, no traces, and no axes."""
    fig = go.Figure()
    fig.add_annotation(
        text=NO_DATA,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 14, "color": PALETTE["text"]},
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(title_text=title)
    return style_figure(fig, legend=False)


def _no_rows(frame: pd.DataFrame | None) -> bool:
    return frame is None or frame.empty


def _numeric(series: pd.Series) -> np.ndarray:
    """Float array with non-numeric and missing entries set to zero."""
    return pd.to_numeric(series, errors="coerce").fillna(0.0).to_numpy(dtype=float)


def pretty_feature(name: str) -> str:
    """Plain-language label for a model feature.

    Strips one known prefix and adds the forecast or source it came from:
    ``fc1_gust_max_mph`` becomes "gust max mph (day-ahead)", ``obs_precip_7d_in`` becomes
    "precip 7d in (observed)". Underscores become spaces; units such as "mph" and "in" stay.
    """
    tag = ""
    for prefix, suffix in _FEATURE_TAGS:
        if name.startswith(prefix):
            name = name[len(prefix) :]
            tag = suffix
            break
    return name.replace("_", " ") + tag


def statewide_line(
    hourly: pd.DataFrame | None, *, title: str = "Statewide customers out"
) -> go.Figure:
    """Statewide customers out over time.

    Expects ``customers_out`` plus either ``ts_local`` (preferred) or ``ts_hour`` for the x axis.
    """
    if _no_rows(hourly):
        return _empty(title)
    x_col = "ts_local" if "ts_local" in hourly.columns else "ts_hour"
    fig = go.Figure(
        go.Scatter(
            x=hourly[x_col],
            y=hourly["customers_out"],
            mode="lines",
            name="Actual",
            line={"color": PALETTE["actual"], "width": 2},
        )
    )
    fig.update_layout(title_text=title)
    fig.update_yaxes(title_text="Customers out")
    return style_figure(fig, legend=False)


def ami_timeline(ami: pd.DataFrame | None) -> go.Figure:
    """Daily AMI events (top) and voltage spread (bottom), with red markers on single days.

    Expects ``date``, ``momentary_count``, ``sag_count``, ``voltage_std_pu`` and ``n_singles``;
    ``incipient_signature_count`` is stacked on top when present.
    """
    if _no_rows(ami):
        return _empty()
    dates = ami["date"]
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.62, 0.38],
    )
    fig.add_trace(
        go.Bar(
            x=dates,
            y=ami["momentary_count"],
            name="Momentaries",
            marker_color=PALETTE["actual"],
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=dates, y=ami["sag_count"], name="Sags", marker_color=PALETTE["accent"]),
        row=1,
        col=1,
    )
    has_signatures = "incipient_signature_count" in ami.columns
    if has_signatures:
        fig.add_trace(
            go.Bar(
                x=dates,
                y=ami["incipient_signature_count"],
                name="Incipient-fault signatures",
                marker_color=PALETTE["M5_cov50"],
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=ami["voltage_std_pu"],
            mode="lines",
            name="Voltage spread (pu)",
            line={"color": PALETTE["alert"], "width": 2},
        ),
        row=2,
        col=1,
    )

    singles = _numeric(ami["n_singles"]) > 0
    if singles.any():
        daily_total = _numeric(ami["momentary_count"]) + _numeric(ami["sag_count"])
        if has_signatures:
            daily_total = daily_total + _numeric(ami["incipient_signature_count"])
        peak = float(daily_total.max())
        marker_y = peak * 1.1 if peak > 0 else 1.0
        fig.add_trace(
            go.Scatter(
                x=dates[singles],
                y=[marker_y] * int(singles.sum()),
                mode="markers",
                name="Actual single",
                marker={"symbol": "x", "size": 11, "color": PALETTE["singles"]},
            ),
            row=1,
            col=1,
        )

    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="Events per day", row=1, col=1)
    fig.update_yaxes(title_text="Voltage spread (pu)", row=2, col=1)
    return style_figure(fig, height=460)


def _waveform_text(block: Mapping[str, Any]) -> str:
    return " · ".join(
        [
            f"RMS {fmt_ratio(block.get('rms_pu'), 2)} pu",
            f"sag {fmt_ratio(block.get('sag_depth_pu'), 2)} pu",
            f"THD {fmt_ratio(block.get('thd_pct'), 1)}%",
            f"{fmt_int(block.get('duration_ms'))} ms",
        ]
    )


def waveform_pair(
    normal: pd.DataFrame | None,
    event: pd.DataFrame | None,
    metrics: Mapping[str, Mapping[str, Any]] | None = None,
) -> go.Figure:
    """Normal and flagged voltage waveforms side by side, with optional metric annotations.

    Each frame has ``t_ms`` and ``voltage_pu``. The event title comes from the first non-null
    ``kind`` value, else "Flagged event". ``metrics`` takes ``{"normal": {...}, "event": {...}}``
    with ``rms_pu``, ``sag_depth_pu``, ``thd_pct`` and ``duration_ms``. If either frame is
    empty, the figure is the "No data" figure.
    """
    if _no_rows(normal) or _no_rows(event):
        return _empty()
    kinds = event["kind"].dropna() if "kind" in event.columns else pd.Series(dtype=object)
    kind = str(kinds.iloc[0]) if len(kinds) else "Flagged event"

    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=("Normal", kind),
        horizontal_spacing=0.08,
    )
    fig.add_trace(
        go.Scatter(
            x=normal["t_ms"],
            y=normal["voltage_pu"],
            mode="lines",
            name="Normal",
            line={"color": PALETTE["accent"], "width": 1.5},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=event["t_ms"],
            y=event["voltage_pu"],
            mode="lines",
            name=kind,
            line={"color": PALETTE["alert"], "width": 1.5},
        ),
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="Time (ms)")
    fig.update_yaxes(title_text="Voltage (pu)", row=1, col=1)

    for col, key in ((1, "normal"), (2, "event")):
        block = (metrics or {}).get(key)
        if block is None:
            continue
        suffix = "" if col == 1 else str(col)
        fig.add_annotation(
            text=_waveform_text(block),
            xref=f"x{suffix} domain",
            yref=f"y{suffix} domain",
            x=0.02,
            y=0.98,
            xanchor="left",
            yanchor="top",
            showarrow=False,
            font={"size": 11, "color": PALETTE["text"]},
            bgcolor=PALETTE["card"],
        )
    return style_figure(fig, height=320, legend=False)


def coverage_bar(coverage: pd.DataFrame | None) -> go.Figure:
    """EAGLE-I rows per year, labelled with the share of expected coverage.

    Expects ``year``, ``eaglei_rows`` and a nullable ``coverage`` fraction. Missing coverage is
    labelled "cov n/a".
    """
    if _no_rows(coverage):
        return _empty()
    labels = [
        "cov n/a" if is_missing(c) else f"cov {fmt_pct(c)}" for c in coverage["coverage"].tolist()
    ]
    fig = go.Figure(
        go.Bar(
            x=coverage["year"].astype(str).tolist(),
            y=coverage["eaglei_rows"].astype(float).tolist(),
            text=labels,
            textposition="outside",
            textfont={"color": PALETTE["text"]},
            marker_color=PALETTE["accent"],
            hovertemplate="%{x}<br>%{y:,.0f} rows<br>%{text}<extra></extra>",
        )
    )
    fig.update_yaxes(title_text="EAGLE-I rows (Michigan)")
    return style_figure(fig, legend=False)


def skill_gauge_text(skill: Mapping[str, Any] | None) -> tuple[str, str]:
    """Headline skill value and its explanation, from the ``skill_retained`` block.

    Reads ``skill["pr_auc"]``, the share of the perfect-forecast PR-AUC gain that day-ahead
    forecasts keep. Returns ``("—", "not available yet")`` when it is None, NaN or absent.
    """
    value = (skill or {}).get("pr_auc")
    if is_missing(value):
        return "—", "not available yet"
    return fmt_pct(value), _SKILL_SUB
