"""Entry point of the Michigan Outage Outlook app (``python -m outage app``).

Sets the page config and shared CSS once, then shows the top navigation bar. The page the
visitor picks runs from ``app/sections/``; all logic lives in ``outage.ui.views``.
"""

from outage.ui.views import common

common.setup_page()
common.top_navigation()
