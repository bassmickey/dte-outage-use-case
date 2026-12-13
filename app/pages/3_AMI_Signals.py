"""AMI Signals page (synthetic AMI layer). All logic lives in outage.ui.views."""

from outage.ui.views import ami, common

common.setup_page("AMI Signals")
ami.render()
