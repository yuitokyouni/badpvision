"""L0 ingest — CFR normalize, metadata, work placement (SPEC 3.4)."""

from __future__ import annotations

from pathlib import Path


def run(video: Path | str, *, force: bool = False) -> Path:
    """Ingest video into work cache. Implemented in M1."""
    raise NotImplementedError("ingest.run is implemented in M1")
