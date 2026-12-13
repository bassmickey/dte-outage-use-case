"""Home page of the Michigan Outage Outlook app. All logic lives in outage.ui.views."""

from outage.ui.views import common, home

common.setup_page("Home")
home.render()
