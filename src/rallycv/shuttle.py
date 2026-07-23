"""TrackNetV3 shuttle inference wrapper (inference only)."""

from __future__ import annotations

from pathlib import Path


def run(video: Path | str, *, force: bool = False) -> Path:
    """Run shuttle tracking. Implemented in M2."""
    raise NotImplementedError("shuttle.run is implemented in M2")
