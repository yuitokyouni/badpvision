"""Tests for cache hashing and config loading."""

from __future__ import annotations

from pathlib import Path

from rallycv.cache import config_hash, load_default_config, video_hash


def test_load_default_config():
    cfg = load_default_config()
    assert cfg["ingest"]["crf"] == 18
    assert cfg["shuttle"]["conf_thr"] == 0.5
    assert cfg["shuttle"]["repo"] == "external/TrackNetV3"
    assert cfg["audio"]["band_hz"] == [1800, 9000]
    assert cfg["hits"]["audio_snap_ms"] == 80
    assert cfg["rallies"]["min_hits"] == 2


def test_config_hash_stable():
    a = config_hash({"crf": 18})
    b = config_hash({"crf": 18})
    c = config_hash({"crf": 19})
    assert a == b
    assert len(a) == 8
    assert a != c


def test_video_hash(tmp_path: Path):
    p = tmp_path / "v.bin"
    p.write_bytes(b"hello-rallycv")
    h = video_hash(p)
    assert len(h) == 12
    assert h == video_hash(p)
