"""Text, HTML, number and figure-style helpers for the Streamlit pages.

Nothing here imports Streamlit. Functions return strings, dicts and plotly figures only.
Every number formatter returns the em dash "—" for None, NA, NaN and infinite values.
Rounding is half-up (so 1234.5 becomes "1,235"), not Python's banker's rounding.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from html import escape
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

MISSING = "—"

BANNER_SYNTHETIC = (
    "Circuit, single-outage and AMI data on this page are synthetic, generated from real "
    "weather and calibrated to real county totals."
)
FOOTER = (
    "Outages: DOE/ORNL EAGLE-I. Weather: NOAA ASOS and National Blend of Models via Iowa "
    "Environmental Mesonet. Storm reports: NOAA NCEI."
)
REAL_DATA_NOTE = "County outages and weather on this page are real (EAGLE-I, NOAA)."
AMI_UPLIFT_CAVEAT = (
    "The AMI uplift is designed into the synthetic data, so it shows what AMI could add under "
    "our assumptions and needs real AMI data to confirm."
)
COST_PLACEHOLDER_NOTE = (
    "The default truck-roll cost is a placeholder for planning, not DTE's real cost."
)

PALETTE: dict[str, str] = {
    "M5": "#22D3EE",
    "M5_cov50": "#A78BFA",
    "baseline": "#64748B",
    "actual": "#94A3B8",
    "predicted": "#22D3EE",
    "alert": "#F59E0B",
    "singles": "#F87171",
    "accent": "#22D3EE",
    "text": "#E5E7EB",
    "grid": "#1F2A44",
    "card": "#111A2E",
    "background": "#0B1220",
}

CSS = """
<style>
.block-container { padding-top: 1.2rem; padding-bottom: 1rem; max-width: 1200px; }
.kpi-card {
  background: #111A2E; border: 1px solid #1F2A44; border-radius: 14px;
  padding: 14px 16px; margin-bottom: 8px;
}
.kpi-label {
  font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: #94A3B8;
}
.kpi-value { font-size: 1.9rem; font-weight: 700; color: #22D3EE; line-height: 1.15; }
.kpi-sub { font-size: 0.8rem; color: #94A3B8; }
.banner-synthetic {
  border-left: 4px solid #F59E0B; background: rgba(245, 158, 11, 0.10);
  padding: 10px 14px; border-radius: 8px; color: #E5E7EB; font-size: 0.9rem;
  margin-bottom: 12px;
}
.footer {
  font-size: 0.75rem; color: #94A3B8; border-top: 1px solid #1F2A44;
  padding-top: 8px; margin-top: 24px;
}
</style>
"""


def is_missing(x: object) -> bool:
    """True for None, pd.NA, and floats that are NaN or infinite. False for everything else."""
    if x is None or x is pd.NA:
        return True
    return isinstance(x, (float, np.floating)) and not bool(np.isfinite(x))


def _round_str(value: float, digits: int) -> str:
    """Format with half-up rounding and thousands separators; no sign on a zero result."""
    quantum = Decimal(1).scaleb(-digits)
    rounded = Decimal(repr(float(value))).quantize(quantum, rounding=ROUND_HALF_UP)
    if rounded.is_zero():
        rounded = abs(rounded)
    return f"{rounded:,.{digits}f}"


def fmt_pct(x: float | None, digits: int = 0) -> str:
    """Share as a percentage: 0.234 becomes "23%"."""
    if is_missing(x):
        return MISSING
    return _round_str(float(x) * 100, digits) + "%"


def fmt_prob(x: float | None) -> str:
    """Probability as a percentage, with "<1%" for tiny positive values: 0.004 becomes "<1%"."""
    if is_missing(x):
        return MISSING
    if 0 < x < 0.01:
        return "<1%"
    return fmt_pct(x, 0)


def fmt_int(x: float | None) -> str:
    """Whole number with thousands separators: 12345.6 becomes "12,346"."""
    if is_missing(x):
        return MISSING
    return _round_str(x, 0)


def fmt_money(x: float | None) -> str:
    """Whole dollars: 1234.5 becomes "$1,235" and -1234.5 becomes "-$1,235"."""
    if is_missing(x):
        return MISSING
    text = _round_str(x, 0)
    if text.startswith("-"):
        return "-$" + text[1:]
    return "$" + text


def fmt_ratio(x: float | None, digits: int = 2) -> str:
    """Plain decimal ratio: 0.6234 becomes "0.62"."""
    if is_missing(x):
        return MISSING
    return _round_str(x, digits)


def kpi_card(label: str, value: str, sub: str = "") -> str:
    """HTML for one rounded KPI card. Every argument is HTML-escaped."""
    parts = [
        '<div class="kpi-card">',
        f'<div class="kpi-label">{escape(label)}</div>',
        f'<div class="kpi-value">{escape(value)}</div>',
    ]
    if sub:
        parts.append(f'<div class="kpi-sub">{escape(sub)}</div>')
    parts.append("</div>")
    return "".join(parts)


def banner_html(text: str = BANNER_SYNTHETIC) -> str:
    """Amber banner that flags synthetic content. The text is HTML-escaped."""
    return f'<div class="banner-synthetic">{escape(text)}</div>'


def footer_html(text: str = FOOTER) -> str:
    """Muted source footer. The text is HTML-escaped."""
    return f'<div class="footer">{escape(text)}</div>'


def style_figure(fig: go.Figure, *, height: int | None = None, legend: bool = True) -> go.Figure:
    """Apply the dark theme to a plotly figure in place and return it.

    Backgrounds are transparent, text and grid use the theme colors, margins are compact, and
    the legend (when shown) sits in a horizontal row above the plot.
    """
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": PALETTE["text"], "size": 12},
        margin={"l": 48, "r": 16, "t": 56 if legend else 40, "b": 44},
        showlegend=legend,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": PALETTE["text"]},
        },
        hoverlabel={"bgcolor": PALETTE["card"], "font": {"color": PALETTE["text"]}},
    )
    if height is not None:
        fig.update_layout(height=height)
    axis_style: dict[str, Any] = {
        "gridcolor": PALETTE["grid"],
        "zerolinecolor": PALETTE["grid"],
        "linecolor": PALETTE["grid"],
    }
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    return fig


def fmt_delta(x: float | None, digits: int = 0) -> str:
    """Signed change for a metric delta: 2 becomes "+2", -1.25 with one digit "-1.3", 0 "0"."""
    if is_missing(x):
        return MISSING
    text = _round_str(x, digits)
    return text if text.startswith("-") or float(text.replace(",", "")) == 0 else "+" + text
