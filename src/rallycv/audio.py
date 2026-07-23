"""Audio onset detection (auxiliary sensor for hit fusion)."""

from __future__ import annotations

from pathlib import Path


def extract_onsets(video: Path | str, config: dict | None = None) -> list[float]:
    """Return onset times in seconds. Implemented in M3."""
    raise NotImplementedError("audio.extract_onsets is implemented in M3")
