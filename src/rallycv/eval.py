"""Layered evaluation metrics against golden CSV (SPEC 3.2 / M4)."""

from __future__ import annotations

from pathlib import Path


def run(video: Path | str) -> None:
    """Evaluate detections. Implemented in M4."""
    raise NotImplementedError("eval.run is implemented in M4")
