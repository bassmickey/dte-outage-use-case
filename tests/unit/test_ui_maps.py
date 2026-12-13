"""Unit tests for outage.ui.maps (plotly map figures, no Streamlit)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import pytest

from outage.ui import maps

pytestmark = pytest.mark.unit


def _geojson() -> dict:
    """Three tiny square counties keyed by county_fips in properties."""
    features = []
    for i, (fips, name) in enumerate([("26001", "Alpha"), ("26002", "Beta"), ("26003", "Gamma")]):
        x = -84.0 + i
        features.append(
            {
                "type": "Feature",
                "properties": {"county_fips": fips, "county": name},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[x, 42.0], [x, 43.0], [x + 0.9, 43.0], [x, 42.0]]],
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def _hourly(hours: list[str], pct_by_hour: list[float] | None = None) -> pd.DataFrame:
    """County hourly frame: 3 counties per hour, pct_out equal per hour unless given."""
    rows = []
    for h_index, hour in enumerate(hours):
        base = pct_by_hour[h_index] if pct_by_hour is not None else float(h_index)
        for fips, name in [("26001", "Alpha"), ("26002", "Beta"), ("26003", "Gamma")]:
            rows.append(
                {
                    "county_fips": fips,
                    "county": name,
                    "ts_local": hour,
                    "pct_out": base + int(fips[-1]),
                    "customers_out": int(base * 100) + int(fips[-1]),
                }
            )
    return pd.DataFrame(rows)


HOURS = ["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 02:00"]


def _day_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "county_fips": ["26001", "26002", "26003"],
            "county": ["Alpha", "Beta", "Gamma"],
            "p_day_ahead": [0.05, 0.4, 0.9],
            "driver_1": ["wind", "heat", ""],
            "driver_2": ["", "rain", ""],
            "driver_3": ["", "", ""],
        }
    )


def _circuits() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "circuit_id": ["C-1", "C-2"],
            "county_fips": ["26001", "26002"],
            "lat": [42.3, 42.9],
            "lon": [-83.1, -83.5],
            "n_customers": [100, 2000],
            "risk": [0.2, 0.9],
            "driver_1": ["", "heat"],
        }
    )


# ---------------------------------------------------------------------------
# resolve_map_style / outline_layer
# ---------------------------------------------------------------------------


def test_resolve_map_style_returns_preferred_when_tiles_ok() -> None:
    # Arrange
    preferred = "carto-darkmatter"

    # Act
    result = maps.resolve_map_style(preferred, tiles_ok=True)

    # Assert
    assert result == preferred


def test_resolve_map_style_returns_fallback_when_tiles_not_ok() -> None:
    # Arrange
    # (defaults: preferred carto-darkmatter, fallback white-bg)

    # Act
    result = maps.resolve_map_style(tiles_ok=False)

    # Assert
    assert result == "white-bg"


def test_outline_layer_draws_line_from_geojson() -> None:
    # Arrange
    geojson = _geojson()

    # Act
    layer = maps.outline_layer(geojson)

    # Assert
    assert layer["type"] == "line"
    assert layer["source"] is geojson
    assert layer["color"] == maps.OUTLINE_COLOR


# ---------------------------------------------------------------------------
# actual_outage_map
# ---------------------------------------------------------------------------


def test_actual_outage_map_is_animated_choropleth_with_one_frame_per_hour() -> None:
    # Arrange
    hourly = _hourly(HOURS)

    # Act
    fig = maps.actual_outage_map(hourly, _geojson())

    # Assert
    assert isinstance(fig, go.Figure)
    assert fig.data[0].type == "choroplethmap"
    assert len(fig.frames) == len(HOURS)
    assert fig.layout.meta == {"truncated": False}


def test_actual_outage_map_frames_carry_colours_but_not_the_county_shapes() -> None:
    # Arrange
    hourly = _hourly(HOURS)

    # Act
    fig = maps.actual_outage_map(hourly, _geojson())

    # Assert: the base trace keeps the shapes, frames only the new values
    assert fig.data[0].geojson is not None
    assert all(trace.geojson is None for frame in fig.frames for trace in frame.data)
    assert all(len(frame.data[0].z) == 3 for frame in fig.frames)
    assert "geojson" not in fig.frames[0].to_plotly_json()["data"][0]
    assert fig.layout.sliders[0].currentvalue.prefix == "Hour: "


def test_actual_outage_map_frames_are_chronological() -> None:
    # Arrange
    hourly = _hourly(list(reversed(HOURS)))

    # Act
    fig = maps.actual_outage_map(hourly, _geojson())

    # Assert
    slider_values = [step.label for step in fig.layout.sliders[0].steps]
    assert slider_values == HOURS
    assert [frame.name for frame in fig.frames] == HOURS


def test_actual_outage_map_keeps_color_range_fixed_across_frames() -> None:
    # Arrange
    hourly = _hourly(HOURS, pct_by_hour=[2.0, 8.0, 5.0])

    # Act
    fig = maps.actual_outage_map(hourly, _geojson())

    # Assert
    assert fig.layout.coloraxis.cmin == 0.0
    assert fig.layout.coloraxis.cmax == pytest.approx(max(1.0, hourly["pct_out"].quantile(0.99)))
    for frame in fig.frames:
        assert frame.data[0].zmin is None
        assert frame.data[0].zmax is None


def test_actual_outage_map_range_max_defaults_to_one_for_small_values() -> None:
    # Arrange
    hourly = _hourly(HOURS)
    hourly["pct_out"] = 0.5

    # Act
    fig = maps.actual_outage_map(hourly, _geojson())

    # Assert
    assert fig.layout.coloraxis.cmax == 1.0


def test_actual_outage_map_range_max_defaults_to_one_when_pct_is_all_nan() -> None:
    # Arrange
    hourly = _hourly(HOURS)
    hourly["pct_out"] = float("nan")

    # Act
    fig = maps.actual_outage_map(hourly, _geojson())

    # Assert
    assert fig.layout.coloraxis.cmax == 1.0


def test_actual_outage_map_uses_explicit_range_max() -> None:
    # Arrange
    hourly = _hourly(HOURS)

    # Act
    fig = maps.actual_outage_map(hourly, _geojson(), range_max=40)

    # Assert
    assert fig.layout.coloraxis.cmax == 40.0


def test_actual_outage_map_caps_frames_and_sets_truncated_meta() -> None:
    # Arrange
    hourly = _hourly(HOURS)

    # Act
    fig = maps.actual_outage_map(hourly, _geojson(), max_frames=2)

    # Assert
    assert len(fig.frames) == 2
    assert [frame.name for frame in fig.frames] == HOURS[:2]
    assert fig.layout.meta == {"truncated": True}


def test_actual_outage_map_uses_featureidkey_and_locations() -> None:
    # Arrange
    hourly = _hourly(HOURS)

    # Act
    fig = maps.actual_outage_map(hourly, _geojson())

    # Assert
    trace = fig.data[0]
    assert trace.featureidkey == "properties.county_fips"
    assert list(trace.locations) == list(hourly.loc[hourly.ts_local == HOURS[0], "county_fips"])


def test_actual_outage_map_hover_shows_county_pct_and_customers() -> None:
    # Arrange
    hourly = _hourly(HOURS)

    # Act
    fig = maps.actual_outage_map(hourly, _geojson())

    # Assert
    trace = fig.data[0]
    assert "%{hovertext}" in trace.hovertemplate
    assert "% customers out" in trace.hovertemplate
    assert "Customers out" in trace.hovertemplate
    assert fig.layout.coloraxis.colorbar.title.text == "% customers out"


def test_actual_outage_map_without_county_column_has_no_hover_name() -> None:
    # Arrange
    hourly = _hourly(HOURS).drop(columns=["county"])

    # Act
    fig = maps.actual_outage_map(hourly, _geojson())

    # Assert
    assert "%{hovertext}" not in fig.data[0].hovertemplate
    assert len(fig.frames) == len(HOURS)


def test_actual_outage_map_sets_300ms_frame_duration_and_readable_controls() -> None:
    # Arrange
    hourly = _hourly(HOURS)

    # Act
    fig = maps.actual_outage_map(hourly, _geojson())

    # Assert
    play_args = fig.layout.updatemenus[0].buttons[0].args[1]
    assert play_args["frame"]["duration"] == 300
    for step in fig.layout.sliders[0].steps:
        assert step.args[1]["frame"]["duration"] == 300
    assert fig.layout.sliders[0].font.color == maps.TEXT_COLOR
    assert fig.layout.updatemenus[0].font.color == maps.TEXT_COLOR


def test_actual_outage_map_dark_style_has_no_outline_layer() -> None:
    # Arrange
    hourly = _hourly(HOURS)

    # Act
    fig = maps.actual_outage_map(hourly, _geojson(), map_style="carto-darkmatter")

    # Assert
    assert fig.layout.map.style == "carto-darkmatter"
    assert not fig.layout.map.layers


def test_actual_outage_map_white_bg_adds_outline_layer_and_marker_lines() -> None:
    # Arrange
    hourly = _hourly(HOURS)
    geojson = _geojson()

    # Act
    fig = maps.actual_outage_map(hourly, geojson, map_style="white-bg")

    # Assert
    assert fig.layout.map.style == "white-bg"
    assert len(fig.layout.map.layers) == 1
    assert fig.layout.map.layers[0].color == maps.OUTLINE_COLOR
    assert fig.data[0].marker.line.color == maps.OUTLINE_COLOR


def test_actual_outage_map_empty_input_returns_annotation_and_no_frames() -> None:
    # Arrange
    empty = _hourly(HOURS).iloc[0:0]

    # Act
    fig = maps.actual_outage_map(empty, _geojson())

    # Assert
    assert len(fig.frames) == 0
    assert len(fig.data) == 0
    assert [a.text for a in fig.layout.annotations] == ["No outage data for this period"]


# ---------------------------------------------------------------------------
# predicted_risk_map
# ---------------------------------------------------------------------------


def test_predicted_risk_map_uses_fixed_zero_to_one_scale_and_title() -> None:
    # Arrange
    day = _day_frame()

    # Act
    fig = maps.predicted_risk_map(day, _geojson(), "p_day_ahead", title="Day ahead")

    # Assert
    assert fig.data[0].type == "choroplethmap"
    assert fig.layout.coloraxis.cmin == 0.0
    assert fig.layout.coloraxis.cmax == 1.0
    assert fig.layout.coloraxis.colorbar.title.text == "P(outage day)"
    assert fig.layout.title.text == "Day ahead"


def test_predicted_risk_map_without_title_has_no_title_text() -> None:
    # Arrange
    day = _day_frame()

    # Act
    fig = maps.predicted_risk_map(day, _geojson(), "p_day_ahead")

    # Assert
    assert fig.layout.title.text is None


def test_predicted_risk_map_hover_includes_driver_columns_and_county() -> None:
    # Arrange
    day = _day_frame()

    # Act
    fig = maps.predicted_risk_map(day, _geojson(), "p_day_ahead")

    # Assert
    hovertemplate = fig.data[0].hovertemplate
    assert "%{hovertext}" in hovertemplate
    assert "driver_1" in hovertemplate
    assert "driver_2" in hovertemplate
    assert "driver_3" in hovertemplate
    assert "county_fips=" not in hovertemplate


def test_predicted_risk_map_without_driver_columns_omits_driver_hover() -> None:
    # Arrange
    day = _day_frame()[["county_fips", "county", "p_day_ahead"]]

    # Act
    fig = maps.predicted_risk_map(day, _geojson(), "p_day_ahead")

    # Assert
    assert "driver_" not in fig.data[0].hovertemplate


def test_predicted_risk_map_without_county_column_has_no_hover_name() -> None:
    # Arrange
    day = _day_frame().drop(columns=["county"])

    # Act
    fig = maps.predicted_risk_map(day, _geojson(), "p_day_ahead")

    # Assert
    assert "%{hovertext}" not in fig.data[0].hovertemplate


def test_predicted_risk_map_white_bg_draws_outlines() -> None:
    # Arrange
    day = _day_frame()

    # Act
    fig = maps.predicted_risk_map(day, _geojson(), "p_day_ahead", map_style="white-bg")

    # Assert
    assert fig.layout.map.style == "white-bg"
    assert len(fig.layout.map.layers) == 1
    assert fig.data[0].marker.line.color == maps.OUTLINE_COLOR


# ---------------------------------------------------------------------------
# circuit_risk_map
# ---------------------------------------------------------------------------


def test_circuit_risk_map_is_scattermap_centered_on_dte() -> None:
    # Arrange
    circuits = _circuits()

    # Act
    fig = maps.circuit_risk_map(circuits)

    # Assert
    assert fig.data[0].type == "scattermap"
    assert fig.layout.map.center.lat == maps.DTE_CENTER["lat"]
    assert fig.layout.map.center.lon == maps.DTE_CENTER["lon"]
    assert fig.layout.map.zoom == maps.DTE_ZOOM
    assert fig.layout.coloraxis.cmin == 0.0
    assert fig.layout.coloraxis.cmax == 1.0


def test_circuit_risk_map_hover_shows_id_risk_customers_and_driver() -> None:
    # Arrange
    circuits = _circuits()

    # Act
    fig = maps.circuit_risk_map(circuits)

    # Assert
    hovertemplate = fig.data[0].hovertemplate
    assert "%{hovertext}" in hovertemplate
    assert "Risk=" in hovertemplate
    assert "Customers=" in hovertemplate
    assert "Main driver=" in hovertemplate
    assert "lat=" not in hovertemplate


def test_circuit_risk_map_white_bg_with_geojson_draws_outlines() -> None:
    # Arrange
    circuits = _circuits()

    # Act
    fig = maps.circuit_risk_map(circuits, map_style="white-bg", geojson=_geojson())

    # Assert
    assert fig.layout.map.style == "white-bg"
    assert len(fig.layout.map.layers) == 1


def test_circuit_risk_map_white_bg_without_geojson_has_no_outline_layer() -> None:
    # Arrange
    circuits = _circuits()

    # Act
    fig = maps.circuit_risk_map(circuits, map_style="white-bg")

    # Assert
    assert not fig.layout.map.layers


def test_circuit_risk_map_dark_style_ignores_geojson() -> None:
    # Arrange
    circuits = _circuits()

    # Act
    fig = maps.circuit_risk_map(circuits, map_style="carto-darkmatter", geojson=_geojson())

    # Assert
    assert not fig.layout.map.layers


# ---------------------------------------------------------------------------
# add_storm_reports
# ---------------------------------------------------------------------------


def _storm_reports() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "lat": [42.5, 43.1],
            "lon": [-83.0, -84.2],
            "event_type": ["Hail", "Thunderstorm Wind"],
            "date": [pd.Timestamp("2024-06-01").date(), pd.Timestamp("2024-06-02").date()],
            "magnitude": pd.array([1.5, None], dtype="Float64"),
        }
    )


def test_circuit_score_map_colours_by_the_named_column_with_its_label() -> None:
    # Arrange
    circuits = _circuits().assign(veg_score=[0.25, 0.75])

    # Act
    fig = maps.circuit_score_map(
        circuits,
        value_col="veg_score",
        label="Vegetation risk",
        hover_data={"lat": False, "lon": False, "veg_score": ":.2f"},
        tick_format=".1f",
    )

    # Assert
    assert fig.data[0].type == "scattermap"
    assert list(fig.data[0].marker.color) == [0.25, 0.75]
    assert fig.layout.coloraxis.colorbar.title.text == "Vegetation risk"
    assert fig.layout.coloraxis.colorbar.tickformat == ".1f"
    assert fig.layout.coloraxis.cmin == 0.0
    assert fig.layout.coloraxis.cmax == 1.0


def test_circuit_score_map_hover_shows_only_the_named_columns() -> None:
    # Arrange
    circuits = _circuits().assign(veg_score=[0.25, 0.75])

    # Act
    fig = maps.circuit_score_map(
        circuits,
        value_col="veg_score",
        label="Vegetation risk",
        hover_data={"lat": False, "lon": False, "veg_score": ":.2f", "n_customers": ":,"},
        labels={"n_customers": "Customers"},
    )

    # Assert
    hovertemplate = fig.data[0].hovertemplate
    assert "Vegetation risk=" in hovertemplate
    assert "Customers=" in hovertemplate
    assert "lat=" not in hovertemplate


def test_circuit_score_map_white_bg_outlines_the_counties_it_is_given() -> None:
    # Arrange
    circuits = _circuits().assign(veg_score=[0.25, 0.75])

    # Act
    fig = maps.circuit_score_map(
        circuits,
        value_col="veg_score",
        label="Vegetation risk",
        hover_data={"veg_score": ":.2f"},
        map_style="white-bg",
        geojson=_geojson(),
    )

    # Assert
    assert fig.layout.map.style == "white-bg"
    assert len(fig.layout.map.layers) == 1


def test_add_storm_reports_adds_named_scattermap_trace() -> None:
    # Arrange
    fig = maps.actual_outage_map(_hourly(HOURS), _geojson())
    n_before = len(fig.data)

    # Act
    result = maps.add_storm_reports(fig, _storm_reports())

    # Assert
    assert result is fig
    assert len(fig.data) == n_before + 1
    storm = fig.data[-1]
    assert storm.type == "scattermap"
    assert storm.name == "Storm reports"
    assert "%{customdata[0]}" in storm.hovertemplate
    assert "%{customdata[1]}" in storm.hovertemplate
    assert "%{customdata[2]}" in storm.hovertemplate


def test_add_storm_reports_is_static_on_animated_figure() -> None:
    # Arrange
    fig = maps.actual_outage_map(_hourly(HOURS), _geojson())

    # Act
    maps.add_storm_reports(fig, _storm_reports())

    # Assert
    assert len(fig.frames) == len(HOURS)
    for frame in fig.frames:
        assert frame.traces == (0,)
        assert len(frame.data) == 1


def test_add_storm_reports_keeps_explicit_frame_traces() -> None:
    # Arrange
    fig = maps.actual_outage_map(_hourly(HOURS), _geojson())
    for frame in fig.frames:
        frame.traces = [0]

    # Act
    maps.add_storm_reports(fig, _storm_reports())

    # Assert
    assert all(tuple(frame.traces) == (0,) for frame in fig.frames)


def test_add_storm_reports_on_static_figure_adds_trace_without_frames() -> None:
    # Arrange
    fig = maps.circuit_risk_map(_circuits())

    # Act
    maps.add_storm_reports(fig, _storm_reports())

    # Assert
    assert len(fig.frames) == 0
    assert fig.data[-1].name == "Storm reports"


def test_add_storm_reports_labels_missing_magnitude_as_na() -> None:
    # Arrange
    fig = maps.circuit_risk_map(_circuits())

    # Act
    maps.add_storm_reports(fig, _storm_reports())

    # Assert
    customdata = fig.data[-1].customdata
    assert customdata[0][2] == "1.5"
    assert customdata[1][2] == "n/a"
    assert customdata[1][0] == "Thunderstorm Wind"


def test_add_storm_reports_skips_empty_reports() -> None:
    # Arrange
    fig = maps.circuit_risk_map(_circuits())
    n_before = len(fig.data)

    # Act
    result = maps.add_storm_reports(fig, _storm_reports().iloc[0:0])

    # Assert
    assert result is fig
    assert len(fig.data) == n_before


def test_actual_outage_map_opens_on_the_hour_with_most_customers_out() -> None:
    # Arrange: the middle hour is the peak
    hourly = _hourly(HOURS, pct_by_hour=[1.0, 9.0, 2.0])

    # Act
    fig = maps.actual_outage_map(hourly, _geojson())

    # Assert
    assert fig.layout.sliders[0].active == 1
    assert list(fig.data[0].z) == list(fig.frames[1].data[0].z)
    assert fig.data[0].geojson is not None


def test_actual_outage_map_stays_on_the_first_hour_when_nothing_is_out() -> None:
    # Arrange
    hourly = _hourly(HOURS).assign(customers_out=0)

    # Act
    fig = maps.actual_outage_map(hourly, _geojson())

    # Assert
    assert not fig.layout.sliders[0].active
    assert list(fig.data[0].z) == list(fig.frames[0].data[0].z)


def test_actual_outage_map_with_one_hour_keeps_its_only_frame() -> None:
    # Arrange
    one_hour = _hourly(HOURS[:1])

    # Act
    fig = maps.actual_outage_map(one_hour, _geojson())

    # Assert
    assert len(fig.frames) < 2  # plotly makes no frames for a single animation value
    assert list(fig.data[0].z) == [1.0, 2.0, 3.0]
