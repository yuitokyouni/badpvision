"""Tests for L0 ingest (CFR + cache)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from rallycv.ingest import choose_cfr_fps, run


def _make_test_mp4(path: Path, *, fps: int = 30, frames: int = 15, size: str = "64x48") -> Path:
    """Generate a tiny CFR mp4 with ffmpeg (no audio)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size={size}:rate={fps}:duration={frames / fps}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return path


def test_choose_cfr_fps():
    assert choose_cfr_fps(29.97) == 30
    assert choose_cfr_fps(30.0) == 30
    assert choose_cfr_fps(59.94) == 60
    assert choose_cfr_fps(60.0) == 60
    assert choose_cfr_fps(45.0) == 30  # equidistant → 30 (<=)


def test_ingest_cache_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "default.yaml").write_text(
        "ingest:  { crf: 18 }\n"
        'shuttle: { weights: "data/models/TrackNet_best.pt",\n'
        '           inpaint_weights: "data/models/InpaintNet_best.pt",\n'
        "           conf_thr: 0.5, batch: 8 }\n"
        "audio:   { band_hz: [1800, 9000], frame_ms: 5, mad_k: 4.0 }\n"
        "hits:    { smooth_win: 7, angle_deg: 55, min_gap_s: 0.25, audio_snap_ms: 80 }\n"
        "rallies: { min_track_s: 1.0, max_hit_gap_s: 2.0, min_hits: 2 }\n",
        encoding="utf-8",
    )
    video = _make_test_mp4(tmp_path / "sample.mp4")

    out1 = run(video)
    meta1 = json.loads((out1 / "meta.json").read_text(encoding="utf-8"))
    assert meta1["fps"] == 30
    assert meta1["width"] == 64
    assert meta1["height"] == 48
    assert (out1 / "video.mp4").is_file()
    assert (out1 / "manifest.json").is_file()
    mtime1 = (out1 / "video.mp4").stat().st_mtime_ns

    out2 = run(video)
    assert out2 == out1
    mtime2 = (out2 / "video.mp4").stat().st_mtime_ns
    assert mtime2 == mtime1  # cache hit: not rewritten

    out3 = run(video, force=True)
    assert out3 == out1
    mtime3 = (out3 / "video.mp4").stat().st_mtime_ns
    assert mtime3 != mtime1  # force rebuild
