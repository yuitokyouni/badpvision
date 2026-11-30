"""ingest の単体テスト。ffmpeg で生成した短い合成動画を使う(M1 の完了条件は実動画で別途確認する)。"""

import shutil
import subprocess
import unicodedata

import pytest

from rallycv import cache, ingest

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg が無い")


def _make(path, rate="30000/1001", extra=()):
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate={rate}",
         "-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=48000",
         "-t", "1", "-c:v", "libx264", "-c:a", "aac", *extra, str(path)],
        check=True)
    return path


def _cfg(tmp_path, **ing):
    cfg = cache.load_config()
    cfg["paths"] = {"work": str(tmp_path / "work")}
    cfg["ingest"] = {**cfg["ingest"], **ing}
    return cfg


def test_target_fps():
    assert ingest.target_fps(29.97) == 30
    assert ingest.target_fps(25) == 30
    assert ingest.target_fps(59.94) == 60
    assert ingest.target_fps(120) == 60


def test_video_id_nfc():
    nfc = "西澤vs塚崎のコピー"
    nfd = unicodedata.normalize("NFD", nfc) + ".MOV"  # macOS のファイル名は NFD になりうる
    assert nfd[:-4] != nfc
    assert ingest.video_id_of(nfd) == nfc


def test_ingest_cfr_and_cache(tmp_path, caplog):
    src = _make(tmp_path / "a.mov")
    cfg = _cfg(tmp_path)
    m1 = ingest.run(src, cfg)
    assert (m1.fps, m1.W, m1.H) == (30, 320, 180)
    assert m1.F == 30 and m1.dur == pytest.approx(1.0)
    assert m1.has_audio
    caplog.set_level("INFO")
    m2 = ingest.run(src, cfg)
    assert m2 == m1
    assert any("cache hit" in r.message for r in caplog.records)


def test_hdr_stops(tmp_path):
    src = _make(tmp_path / "hdr.mov", extra=("-color_trc", "arib-std-b67", "-color_primaries", "bt2020",
                                              "-colorspace", "bt2020nc"))
    with pytest.raises(ingest.IngestError, match="HDR"):
        ingest.run(src, _cfg(tmp_path))
    with pytest.raises(ingest.IngestError, match="tonemap_vf が空"):
        ingest.run(src, _cfg(tmp_path, hdr_policy="tonemap"))
