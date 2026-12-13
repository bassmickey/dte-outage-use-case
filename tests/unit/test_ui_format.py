"""Unit tests for outage.ui.format (text, HTML, number formatting and figure style)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from outage.ui.format import (
    AMI_UPLIFT_CAVEAT,
    BANNER_SYNTHETIC,
    COST_PLACEHOLDER_NOTE,
    CSS,
    FOOTER,
    MISSING,
    PALETTE,
    REAL_DATA_NOTE,
    banner_html,
    fmt_delta,
    fmt_int,
    fmt_money,
    fmt_pct,
    fmt_prob,
    fmt_ratio,
    footer_html,
    is_missing,
    kpi_card,
    style_figure,
)

pytestmark = pytest.mark.unit


def test_banner_and_footer_text_are_exact():
    # Arrange
    expected_banner = (
        "Circuit, single-outage and AMI data on this page are synthetic, generated from real "
        "weather and calibrated to real county totals."
    )
    expected_footer = (
        "Outages: DOE/ORNL EAGLE-I. Weather: NOAA ASOS and National Blend of Models via Iowa "
        "Environmental Mesonet. Storm reports: NOAA NCEI."
    )

    # Act
    banner = BANNER_SYNTHETIC
    footer = FOOTER

    # Assert
    assert banner == expected_banner
    assert footer == expected_footer


def test_notes_are_single_sentences_with_the_expected_content():
    # Arrange
    notes = (REAL_DATA_NOTE, AMI_UPLIFT_CAVEAT, COST_PLACEHOLDER_NOTE)

    # Act
    single_sentences = [note.endswith(".") and ". " not in note for note in notes]

    # Assert
    assert single_sentences == [True, True, True]
    assert REAL_DATA_NOTE == "County outages and weather on this page are real (EAGLE-I, NOAA)."
    assert "needs real AMI data to confirm" in AMI_UPLIFT_CAVEAT
    assert "placeholder" in COST_PLACEHOLDER_NOTE


def test_palette_has_every_role_and_series_colors():
    # Arrange
    roles = [
        "M5",
        "M5_cov50",
        "baseline",
        "actual",
        "predicted",
        "alert",
        "singles",
        "accent",
        "text",
        "grid",
        "card",
        "background",
    ]

    # Act
    missing = [role for role in roles if role not in PALETTE]

    # Assert
    assert missing == []
    assert PALETTE["actual"] == "#94A3B8"
    assert PALETTE["M5"] == PALETTE["predicted"] == PALETTE["accent"] == "#22D3EE"
    assert PALETTE["M5_cov50"] == "#A78BFA"
    assert PALETTE["baseline"] == "#64748B"
    assert PALETTE["alert"] == "#F59E0B"
    assert PALETTE["singles"] == "#F87171"
    assert PALETTE["background"] == "#0B1220"
    assert PALETTE["card"] == "#111A2E"
    assert PALETTE["text"] == "#E5E7EB"
    assert PALETTE["grid"] == "#1F2A44"


def test_css_block_defines_the_required_classes():
    # Arrange
    required = [
        "<style>",
        ".kpi-card",
        "#111A2E",
        "border: 1px solid #1F2A44",
        "border-radius: 14px",
        ".kpi-label",
        "text-transform: uppercase",
        ".kpi-value",
        "#22D3EE",
        ".kpi-sub",
        ".banner-synthetic",
        "border-left: 4px solid #F59E0B",
        ".footer",
        "block-container",
    ]

    # Act
    missing = [item for item in required if item not in CSS]

    # Assert
    assert missing == []
    assert CSS.strip().endswith("</style>")


def test_kpi_card_with_sub_renders_all_three_parts():
    # Arrange
    label, value, sub = "Peak outage", "12,345", "customers out"

    # Act
    html = kpi_card(label, value, sub)

    # Assert
    assert html == (
        '<div class="kpi-card">'
        '<div class="kpi-label">Peak outage</div>'
        '<div class="kpi-value">12,345</div>'
        '<div class="kpi-sub">customers out</div>'
        "</div>"
    )


def test_kpi_card_without_sub_omits_the_sub_line():
    # Arrange
    label, value = "Coverage", "94%"

    # Act
    html = kpi_card(label, value)

    # Assert
    assert "kpi-sub" not in html
    assert html.count("<div") == 3


def test_kpi_card_escapes_every_argument():
    # Arrange
    label = "<b>label</b>"
    value = '"><script>x</script>'
    sub = "a & b"

    # Act
    html = kpi_card(label, value, sub)

    # Assert
    assert "<script>" not in html
    assert "<b>label</b>" not in html
    assert "&lt;b&gt;label&lt;/b&gt;" in html
    assert "&quot;&gt;&lt;script&gt;" in html
    assert "a &amp; b" in html


def test_banner_html_uses_default_text_and_class():
    # Arrange
    expected_text = BANNER_SYNTHETIC

    # Act
    html = banner_html()

    # Assert
    assert html == f'<div class="banner-synthetic">{expected_text}</div>'


def test_banner_html_escapes_custom_text():
    # Arrange
    custom = "<i>Synthetic</i> & illustrative"

    # Act
    html = banner_html(custom)

    # Assert
    assert html == (
        '<div class="banner-synthetic">&lt;i&gt;Synthetic&lt;/i&gt; &amp; illustrative</div>'
    )


def test_footer_html_uses_default_text_and_escapes_custom_text():
    # Arrange
    custom = "Source <NCEI>"

    # Act
    default_html = footer_html()
    custom_html = footer_html(custom)

    # Assert
    assert default_html == f'<div class="footer">{FOOTER}</div>'
    assert custom_html == '<div class="footer">Source &lt;NCEI&gt;</div>'


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, True),
        (pd.NA, True),
        (np.nan, True),
        (float("nan"), True),
        (float("inf"), True),
        (np.float32("nan"), True),
        (0.0, False),
        (3, False),
        ("text", False),
    ],
)
def test_is_missing_classifies_scalars(value, expected):
    # Arrange
    candidate = value

    # Act
    result = is_missing(candidate)

    # Assert
    assert result is expected


@pytest.mark.parametrize(
    ("value", "digits", "expected"),
    [
        (0.234, 0, "23%"),
        (0.234, 1, "23.4%"),
        (0.125, 0, "13%"),
        (1.0, 0, "100%"),
        (1234.5, 0, "123,450%"),
        (-0.001, 0, "0%"),
        (None, 0, MISSING),
        (np.nan, 0, MISSING),
    ],
)
def test_fmt_pct_rounds_half_up_and_blanks_missing(value, digits, expected):
    # Arrange
    x, places = value, digits

    # Act
    text = fmt_pct(x, places)

    # Assert
    assert text == expected


def test_fmt_prob_shows_less_than_one_percent_for_tiny_positive_values():
    # Arrange
    tiny, zero, half, boundary = 0.004, 0.0, 0.5, 0.01

    # Act
    results = [fmt_prob(tiny), fmt_prob(zero), fmt_prob(half), fmt_prob(boundary)]

    # Assert
    assert results == ["<1%", "0%", "50%", "1%"]


def test_fmt_prob_returns_dash_for_missing():
    # Arrange
    missing_value = None

    # Act
    text = fmt_prob(missing_value)

    # Assert
    assert text == MISSING


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (12345.6, "12,346"),
        (1234.5, "1,235"),
        (7, "7"),
        (None, MISSING),
        (np.nan, MISSING),
    ],
)
def test_fmt_int_formats_with_separators(value, expected):
    # Arrange
    x = value

    # Act
    text = fmt_int(x)

    # Assert
    assert text == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1234.5, "$1,235"),
        (-1234.5, "-$1,235"),
        (-0.4, "$0"),
        (0.0, "$0"),
        (None, MISSING),
        (np.nan, MISSING),
    ],
)
def test_fmt_money_handles_sign_and_missing(value, expected):
    # Arrange
    x = value

    # Act
    text = fmt_money(x)

    # Assert
    assert text == expected


@pytest.mark.parametrize(
    ("value", "digits", "expected"),
    [
        (0.6234, 2, "0.62"),
        (0.6234, 3, "0.623"),
        (-0.0001, 2, "0.00"),
        (None, 2, MISSING),
        (np.nan, 2, MISSING),
    ],
)
def test_fmt_ratio_formats_decimals_and_blanks_missing(value, digits, expected):
    # Arrange
    x, places = value, digits

    # Act
    text = fmt_ratio(x, places)

    # Assert
    assert text == expected


def test_style_figure_applies_theme_and_returns_same_object():
    # Arrange
    fig = go.Figure(go.Scatter(x=[1, 2], y=[3, 4]))

    # Act
    styled = style_figure(fig, height=300)

    # Assert
    assert styled is fig
    assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert fig.layout.plot_bgcolor == "rgba(0,0,0,0)"
    assert fig.layout.font.color == PALETTE["text"]
    assert fig.layout.height == 300
    assert fig.layout.showlegend is True
    assert fig.layout.legend.orientation == "h"
    assert fig.layout.legend.yanchor == "bottom"
    assert fig.layout.xaxis.gridcolor == PALETTE["grid"]
    assert fig.layout.yaxis.gridcolor == PALETTE["grid"]


def test_style_figure_without_legend_or_height_leaves_height_unset():
    # Arrange
    fig = go.Figure(go.Scatter(x=[1], y=[1]))

    # Act
    style_figure(fig, legend=False)

    # Assert
    assert fig.layout.showlegend is False
    assert fig.layout.height is None
    assert fig.layout.margin.t == 40


@pytest.mark.parametrize(
    ("value", "digits", "expected"),
    [
        (2, 0, "+2"),
        (-3, 0, "-3"),
        (0, 0, "0"),
        (0.04, 1, "0.0"),
        (-0.04, 1, "0.0"),
        (-1.25, 1, "-1.3"),
        (1234.5, 0, "+1,235"),
        (None, 0, MISSING),
        (float("nan"), 1, MISSING),
    ],
)
def test_fmt_delta_signs_changes_and_leaves_zero_unsigned(value, digits, expected):
    # Arrange
    x, places = value, digits

    # Act
    text = fmt_delta(x, places)

    # Assert
    assert text == expected
