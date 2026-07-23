"""Rally segmentation from hits and track confidence."""

from __future__ import annotations

from pathlib import Path


def run(video: Path | str, *, force: bool = False) -> Path:
    """Segment rallies. Implemented in M3."""
    raise NotImplementedError("rallies.run is implemented in M3")
