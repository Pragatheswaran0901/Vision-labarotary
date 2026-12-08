"""Pytest configuration ensuring workspace-local Keras home and clean test isolation."""

import os
from pathlib import Path

_KERAS_HOME = Path(__file__).resolve().parents[1] / "storage" / ".keras"
_KERAS_HOME.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("KERAS_HOME", str(_KERAS_HOME))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
