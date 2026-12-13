"""About the Data: sources, coverage by year, data-quality rules, the synthetic generator and
the references behind the method."""

from __future__ import annotations

import streamlit as st

from outage.ui import charts
from outage.ui import data as ui_data
from outage.ui.views import common

SOURCES = (
    "**Customers out, county level (real):** DOE/ORNL EAGLE-I, figshare record 24237376.",
    "**Weather (real):** NOAA ASOS surface observations and the National Blend of Models (NBM), "
    "both through the Iowa Environmental Mesonet (IEM).",
    "**Storm events (real):** NOAA NCEI Storm Events Database, used to label storms and to "
    "show storm reports. Never a model feature, since it is written after the fact.",
    "**Geography and population (real):** US Census Bureau.",
)
QUALITY_NOTES = (
    "Outage snapshots are forward-filled for at most 30 minutes. Longer gaps stay empty.",
    "Impossible values are dropped before any aggregation.",
    "Weather stations: up to 3 per county within 75 km, weighted by inverse distance.",
    "2018 coverage is low. Years with coverage under 80% are excluded from training.",
    "Single-customer outages are not in the public data. The circuit and AMI layers use a "
    "proxy, and that proxy is synthetic.",
)
GENERATOR_NOTES = (
    "Circuits are built from census tracts and DTE's county shares.",
    "Single-customer outages come from a weather-driven rate, calibrated so each county's total "
    "is within ±10% of its EAGLE-I total.",
    "AMI signals are tied to incipient faults. About 70% of those faults are detectable in the "
    "meter data.",
    "Every circuit, single and AMI value is SYNTHETIC. The AMI gain is designed into the "
    "generator, so it shows what AMI could add under our assumptions.",
)
REFERENCES = (
    "Brelsford et al. (2024). *Scientific Data* 11:271. doi:10.1038/s41597-024-03095-5",
    "Biswas and Nazari. arXiv:2512.22699.",
    "Sieminski and Donovan. arXiv:2209.03495.",
    "EPRI. *Leveraging AMI Meter Flags to Analyze Momentaries and Voltage Sags.*",
    "US Patent 11,062,212.",
    "Iowa Environmental Mesonet (IEM). ASOS and MOS archives.",
    "NOAA. National Blend of Models (NBM).",
    "NOAA National Centers for Environmental Information. Storm Events Database.",
    "US Census Bureau. Census data used for geography and population.",
)


def _bullets(items: tuple[str, ...]) -> str:
    return "\n".join(f"- {item}" for item in items)


def _content() -> None:
    st.title("About the Data")
    st.markdown("### Sources")
    st.markdown(_bullets(SOURCES))

    st.markdown("### Coverage by year")
    st.plotly_chart(charts.coverage_bar(ui_data.load_table("app_coverage")), width="stretch")
    st.caption(
        "EAGLE-I rows per year for Michigan, labelled with the share of expected coverage. "
        "2018 coverage is low, and years under 80% are excluded from training."
    )

    st.markdown("### Data-quality rules")
    st.markdown(_bullets(QUALITY_NOTES))

    st.markdown("### The synthetic layer")
    st.markdown(_bullets(GENERATOR_NOTES))

    st.markdown("### Model results")
    st.markdown(
        f"Model error tables, charts and the test-period results are in `{common.MODEL_DOC}`."
    )

    st.markdown("### References")
    st.markdown(_bullets(REFERENCES))


def render() -> None:
    """Draw the About the Data page. Shows the "run app-data" notice when the tables are missing."""
    common.no_data_notice()
    _content()
    common.footer()
