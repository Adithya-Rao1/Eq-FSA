"""Host name recorded in run files; EQFSA_HOST_LABEL overrides it so files meant for a public repo carry no real hostname."""
from __future__ import annotations

import os
import socket


def host_label() -> str:
    return os.environ.get("EQFSA_HOST_LABEL") or socket.gethostname()
