"""Project-wide Python startup tweaks.

Keeps emoji/status output from crashing on Windows terminals that still default
to legacy encodings such as cp1252.
"""

import sys


def _configure_stream(stream):
    if hasattr(stream, "reconfigure"):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


_configure_stream(sys.stdout)
_configure_stream(sys.stderr)
