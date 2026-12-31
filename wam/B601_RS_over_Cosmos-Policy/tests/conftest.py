"""Pytest session fixture wiring sanitized placeholder-free test profile."""
import os
from pathlib import Path

os.environ.setdefault(
    "B601_CLIENT_CONFIG",
    str(Path(__file__).resolve().parent / "fixtures" / "real_v0.test.json"),
)
