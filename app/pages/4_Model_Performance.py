"""Model Performance page. All logic lives in outage.ui.views."""

from outage.ui.views import common, performance

common.setup_page("Model Performance")
performance.render()
