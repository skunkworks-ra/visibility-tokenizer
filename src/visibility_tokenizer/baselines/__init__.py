"""Comparison baseline flaggers (`tfcrop`, `tfcrop + rflag`, `aoflagger`)."""

from __future__ import annotations

from .aoflagger import resolve_strategy, run_aoflagger, run_aoflagger_on_arrays
from .casa import run_rflag, run_tfcrop

__all__ = [
    "resolve_strategy",
    "run_aoflagger",
    "run_aoflagger_on_arrays",
    "run_rflag",
    "run_tfcrop",
]
