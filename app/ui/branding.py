"""Logo paths for the PeKa B40 frontend."""

import base64
from pathlib import Path

LOGO_PATH = Path(__file__).resolve().parent / "assets" / "pekalogo.png"

# The logo as a data URI, so the loading screen can show it without a file path
LOGO_DATA_URI = "data:image/png;base64," + base64.b64encode(LOGO_PATH.read_bytes()).decode()