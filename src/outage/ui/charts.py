"""Plotly figures for the Streamlit pages.

Each function returns a ``go.Figure`` already passed through :func:`style_figure`. Empty input
gives a figure with a centred "No data" note and no traces. Nothing here imports Streamlit.

Synthetic-layer charts (circuit, single-outage and AMI) are illustrative; the pages carry the
banner from :mod:`outage.ui.format`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from outage.ui.format import PALETTE, fmt_int, fmt_pct, fmt_ratio, is_missing, style_figure

NO_DATA = "No data"

_SCENARIOS: tuple[tuple[str, str, str], ...] = (
    ("A_perfect", "Perfect forecast", "A_perfect"),
    ("B_day_ahead", "Day-ahead", "B_day_ahead"),
    ("C_two_day", "Two days ahead", "C_two_day"),
    ("D_mismatch", "Obs-trained, fed forecast", "D_mismatch"),
)
_BASELINES: tuple[tuple[str, str], ...] = (
    ("climatology", "Climatology"),
    ("persistence", "Persistence"),
)
_METRIC_LABELS = {"pr_auc": "PR-AUC", "brier": "Brier score", "roc_auc": "ROC-AUC"}
_CURVE_LABELS = {key: label for key, label, _ in _SCENARIOS} | dict(_BASELINES)

_CURVE_FALLBACK = ("#E5E7EB", "#F87171", "#34D399", "#FBBF24")

_CAPTURE_MODELS: tuple[tuple[str, str], ...] = (
    ("M4", "M4 · no AMI"),
    ("M5", "M5 · AMI"),
    ("M5_cov50", "M5 · 50% AMI"),
)
_TOP_KEYS: tuple[tuple[str, str], ...] = (
    ("top_1pct", "Top 1%"),
    ("top_5pct", "Top 5%"),
    ("top_10pct", "Top 10%"),
)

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


def scenario_bars(m1: Mapping[str, Any] | None, metric: str = "pr_auc") -> go.Figure:
    """Bars of one metric across scenarios A to D, then the climatology and persistence baselines.

    ``m1`` holds ``A_perfect``, ``B_day_ahead``, ``C_two_day``, ``D_mismatch`` (each a dict of
    metrics) and ``baselines`` → ``{"climatology": {...}, "persistence": {...}}``. Missing or
    NaN entries are skipped.
    """
    m1 = m1 or {}
    baselines = m1.get("baselines") or {}
    candidates: list[tuple[str, Any, str]] = [
        (label, m1.get(key), PALETTE[color]) for key, label, color in _SCENARIOS
    ]
    candidates += [(label, baselines.get(key), PALETTE["baseline"]) for key, label in _BASELINES]

    labels: list[str] = []
    values: list[float] = []
    colors: list[str] = []
    for label, block, color in candidates:
        value = (block or {}).get(metric)
        if is_missing(value):
            continue
        labels.append(label)
        values.append(float(value))
        colors.append(color)
    if not labels:
        return _empty()

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=[f"{v:.3f}" for v in values],
            textposition="outside",
            textfont={"color": PALETTE["text"]},
            hovertemplate="%{x}<br>%{y:.3f}<extra></extra>",
        )
    )
    fig.update_yaxes(title_text=_METRIC_LABELS.get(metric, metric))
    return style_figure(fig, legend=False)


def reliability_chart(curves: Mapping[str, Sequence[Mapping[str, Any]]] | None) -> go.Figure:
    """Reliability curves: observed frequency against mean predicted probability, per curve.

    Each curve is a list of bins with ``mean_pred``, ``obs_rate`` and ``count``. Bins with a
    missing ``mean_pred`` or ``obs_rate`` are dropped. Known curve names use the palette.
    """
    drawn = {
        name: [
            b
            for b in bins
            if not is_missing(b.get("mean_pred")) and not is_missing(b.get("obs_rate"))
        ]
        for name, bins in (curves or {}).items()
    }
    drawn = {name: bins for name, bins in drawn.items() if bins}
    if not drawn:
        return _empty()

    fig = go.Figure(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect calibration",
            line={"color": PALETTE["baseline"], "dash": "dash"},
            hoverinfo="skip",
        )
    )
    for index, (name, bins) in enumerate(drawn.items()):
        color = PALETTE.get(name, _CURVE_FALLBACK[index % len(_CURVE_FALLBACK)])
        fig.add_trace(
            go.Scatter(
                x=[b["mean_pred"] for b in bins],
                y=[b["obs_rate"] for b in bins],
                mode="lines+markers",
                name=_CURVE_LABELS.get(name, name),
                line={"color": color, "width": 2},
                marker={"color": color, "size": 8},
                customdata=[b.get("count") for b in bins],
                hovertemplate=(
                    "Predicted %{x:.2f}<br>Observed %{y:.2f}<br>n = %{customdata:,}"
                    "<extra>%{fullData.name}</extra>"
                ),
            )
        )
    fig.update_xaxes(range=[0, 1], title_text="Predicted probability")
    fig.update_yaxes(range=[0, 1], title_text="Observed frequency")
    return style_figure(fig)


def capture_chart(circuit_metrics: Mapping[str, Any] | None, *, hidden: bool = False) -> go.Figure:
    """Grouped bars of the share of singles captured in the top 1%, 5% and 10% of circuits.

    Reads ``circuit_metrics[model]["capture"]`` (or ``"capture_hidden"`` when ``hidden``) for
    ``M4``, ``M5`` and ``M5_cov50``, whichever are present.
    """
    metric_key = "capture_hidden" if hidden else "capture"
    labels = [label for _, label in _TOP_KEYS]
    fig = go.Figure()
    for model, legend_name in _CAPTURE_MODELS:
        block = ((circuit_metrics or {}).get(model) or {}).get(metric_key)
        if not block:
            continue
        values = [block.get(key) for key, _ in _TOP_KEYS]
        fig.add_trace(
            go.Bar(
                name=legend_name,
                x=labels,
                y=[None if is_missing(v) else float(v) for v in values],
                marker_color=PALETTE[model],
                text=[fmt_pct(v) for v in values],
                textposition="outside",
                textfont={"color": PALETTE["text"]},
                hovertemplate="%{x}<br>%{y:.1%}<extra>%{fullData.name}</extra>",
            )
        )
    if not fig.data:
        return _empty()

    fig.update_layout(barmode="group")
    fig.update_yaxes(
        tickformat=".0%",
        rangemode="tozero",
        title_text="Share of hidden singles captured" if hidden else "Share of singles captured",
    )
    return style_figure(fig)


def shap_bar(
    records: Sequence[Mapping[str, Any]] | None, *, top: int = 12, title: str = ""
) -> go.Figure:
    """Horizontal bars of the largest mean absolute SHAP values, largest on top.

    Each record has ``feature`` and ``mean_abs_shap``. Names are shown through
    :func:`pretty_feature`.
    """
    usable = [r for r in (records or []) if not is_missing(r.get("mean_abs_shap"))]
    ranked = sorted(usable, key=lambda r: float(r["mean_abs_shap"]), reverse=True)[:top]
    if not ranked:
        return _empty(title)

    fig = go.Figure(
        go.Bar(
            x=[float(r["mean_abs_shap"]) for r in ranked],
            y=[pretty_feature(str(r["feature"])) for r in ranked],
            orientation="h",
            marker_color=PALETTE["accent"],
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="Mean |SHAP|")
    fig.update_layout(title_text=title)
    return style_figure(fig, legend=False)


def tail_scatter(tail: pd.DataFrame | None) -> go.Figure:
    """Predicted against actual outage tail length, one marker per county event.

    Expects ``tail_hours``, ``tail_pred`` and ``peak_customers_out``, with optional
    ``county_fips`` for hover labels. Marker area grows with the square root of the peak.
    """
    if _no_rows(tail):
        return _empty()
    peak = np.clip(_numeric(tail["peak_customers_out"]), 0.0, None)
    top = float(peak.max())
    scale = np.sqrt(peak / top) if top > 0 else np.zeros_like(peak)
    sizes = 6.0 + 22.0 * scale

    actual = tail["tail_hours"].astype(float).to_numpy()
    predicted = tail["tail_pred"].astype(float).to_numpy()
    limit = max(float(np.nanmax(np.concatenate([actual, predicted]))), 1.0) * 1.05

    has_fips = "county_fips" in tail.columns
    hover = "%{text}<br>" if has_fips else ""
    fig = go.Figure(
        go.Scatter(
            x=[0.0, limit],
            y=[0.0, limit],
            mode="lines",
            name="1:1",
            line={"color": PALETTE["baseline"], "dash": "dash"},
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=actual,
            y=predicted,
            mode="markers",
            name="Counties",
            text=tail["county_fips"].astype(str) if has_fips else None,
            customdata=peak,
            marker={
                "size": sizes,
                "color": PALETTE["predicted"],
                "opacity": 0.7,
                "line": {"color": PALETTE["background"], "width": 0.5},
            },
            hovertemplate=(
                hover + "Actual %{x:.1f} h<br>Predicted %{y:.1f} h"
                "<br>Peak %{customdata:,.0f} out<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(title_text="Actual tail (h)", range=[0, limit])
    fig.update_yaxes(title_text="Predicted tail (h)", range=[0, limit])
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
