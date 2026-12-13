"""Unit tests for the M3 tail model helpers."""

from __future__ import annotations

import numpy as np
import pytest

from outage.features import county_features as cf
from outage.models import tail_model as tm

pytestmark = pytest.mark.unit


def test_build_event_table_joins_local_start_date(county_features_df, make_events_fn) -> None:
    # Arrange
    events = make_events_fn(county_features_df, n=20)
    # Act
    table = tm.build_event_table(events, county_features_df, "America/Detroit")
    # Assert
    assert len(table) == 20
    assert set(tm.feature_columns()) <= set(table.columns)
    assert (table["hours_to_peak"] > 0).all()
    assert "customer_hours" not in tm.feature_columns()
    assert np.allclose(table["peak_share"], table["peak_customers_out"] / table["customers"])


def test_build_event_table_drops_days_without_observations(
    county_features_df, make_events_fn
) -> None:
    # Arrange
    feats = county_features_df.copy()
    feats["has_obs"] = 0
    events = make_events_fn(county_features_df, n=10)
    # Act
    table = tm.build_event_table(events, feats, "America/Detroit")
    # Assert
    assert table.empty


def test_split_events_and_median_baselines(cfg, county_features_df, make_events_fn) -> None:
    # Arrange
    table = tm.build_event_table(make_events_fn(county_features_df), county_features_df, cfg.tz)
    # Act
    train, test = tm.split_events(table, cfg)
    base = tm.median_baselines(train, test.assign(county_fips="99999"))
    # Assert
    assert not train["year"].isin([2019, 2024, 2025]).any()
    assert test["year"].isin([2024, 2025]).all()
    overall = train["tail_hours"].median()
    assert np.allclose(base["county_median"], overall)
    assert np.allclose(base["overall_median"], overall)


def test_feature_columns_have_no_weather_version_prefix() -> None:
    # Arrange
    versions = tuple(f"{v}_" for v in cf.VERSIONS if v != "obs")
    # Act
    cols = tm.feature_columns()
    # Assert
    assert not any(c.startswith(versions) for c in cols)
    assert "w_gust_max_mph" in cols
