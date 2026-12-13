"""Statewide Outlook page (real county data). All logic lives in outage.ui.views."""

from outage.ui.views import common, statewide

common.setup_page("Statewide Outlook")
statewide.render()
