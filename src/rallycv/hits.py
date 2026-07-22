"""Hit detection via shuttle trajectory + audio fusion."""

from __future__ import annotations

from pathlib import Path


def run(video: Path | str, *, force: bool = False) -> Path:
    """Detect hits. Implemented in M3."""
    raise NotImplementedError("hits.run is implemented in M3")
