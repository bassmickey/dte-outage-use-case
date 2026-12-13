"""Unit tests for the About the Data view's static content."""

from __future__ import annotations

import pytest

from outage.ui.views import about

pytestmark = pytest.mark.unit


def test_field_table_lists_every_field_with_a_known_status():
    # Arrange
    statuses = {"REAL", "REAL proxy", "REAL aggregates", "SYNTHETIC"}
    # Act
    table = about.field_table()
    lines = table.splitlines()
    # Assert
    assert lines[0] == "| Data | Source | Status |"
    assert len(lines) == 2 + len(about.FIELDS)
    assert {status for _, _, status in about.FIELDS} <= statuses
    assert "| Circuit tree canopy |" in table


def test_sources_name_the_real_condition_inputs():
    # Arrange / Act
    text = " ".join(about.SOURCES)
    # Assert
    assert "NLCD Tree Canopy Cover 2018" in text
    assert "B25034" in text
