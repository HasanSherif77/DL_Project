"""Shared test setup: draw figures without a window system."""
import os

os.environ.setdefault("MPLBACKEND", "Agg")
