"""L0 ingest — CFR normalize, metadata, work placement (SPEC 3.4)."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

from rallycv.cache import (
    cache_hit,
    config_hash,
    load_default_config,
    stage_dir,
    video_hash,
    write_manifest,
)

log = logging.getLogger(__name__)

STAGE = "ingest"


class IngestError(RuntimeError):
    """Raised when ingest cannot proceed."""


def run(video: Path | str, *, force: bool = False) -> Path:
    """Hash → CFR normalize → extract meta → write work + manifest.

    Returns the stage output directory under ``data/work/.../ingest/...``.
    """
    video = Path(video).resolve()
    if not video.is_file():
        raise IngestError(f"video not found: {video}")

    cfg = load_default_config()["ingest"]
    cfg_hash = config_hash(cfg)
    vhash = video_hash(video)
    out_dir = stage_dir(vhash, STAGE, cfg_hash)

    if cache_hit(out_dir, force=force):
        log.info("cache hit: skip ingest (%s)", out_dir)
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    probe = probe_video(video)
    fps = choose_cfr_fps(probe["nominal_fps"])
    crf = int(cfg["crf"])

    out_video = out_dir / "video.mp4"
    cfr_normalize(video, out_video, fps=fps, crf=crf)

    out_probe = probe_video(out_video)
    meta = {
        "video_id": video.stem,
        "source_path": str(video),
        "video_hash": vhash,
        "fps": fps,
        "width": out_probe["width"],
        "height": out_probe["height"],
        "dur": out_probe["duration"],
        "frames": out_probe.get("nb_frames"),
        "nominal_fps_src": probe["nominal_fps"],
        "crf": crf,
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    write_manifest(
        out_dir,
        input_hashes={"video": vhash},
        config=cfg,
        config_hash_str=cfg_hash,
    )
    log.info(
        "ingest done: fps=%s %sx%s dur=%.3fs → %s",
        fps,
        meta["width"],
        meta["height"],
        meta["dur"],
        out_dir,
    )
    return out_dir


def choose_cfr_fps(nominal: float) -> int:
    """Round nominal fps to 30 or 60 (SPEC 3.4)."""
    if abs(nominal - 30.0) <= abs(nominal - 60.0):
        return 30
    return 60


def probe_video(path: Path) -> dict[str, Any]:
    """Extract width, height, duration, nominal fps via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames:format=duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        raw = subprocess.check_output(cmd, text=True)
    except FileNotFoundError as e:
        raise IngestError("ffprobe not found; install ffmpeg") from e
    except subprocess.CalledProcessError as e:
        raise IngestError(f"ffprobe failed for {path}: {e}") from e

    data = json.loads(raw)
    streams = data.get("streams") or []
    if not streams:
        raise IngestError(f"no video stream in {path}")
    stream = streams[0]
    fmt = data.get("format") or {}

    width = int(stream["width"])
    height = int(stream["height"])
    rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "0/1"
    nominal = _parse_rate(rate)
    if nominal <= 0:
        raise IngestError(f"cannot determine fps for {path} (rate={rate!r})")

    duration = float(fmt.get("duration") or 0.0)
    nb_frames = stream.get("nb_frames")
    frames = int(nb_frames) if nb_frames not in (None, "N/A") else None

    return {
        "width": width,
        "height": height,
        "duration": duration,
        "nominal_fps": nominal,
        "nb_frames": frames,
    }


def _parse_rate(rate: str) -> float:
    if "/" in rate:
        num_s, den_s = rate.split("/", 1)
        num, den = float(num_s), float(den_s)
        if den == 0:
            return 0.0
        return num / den
    return float(rate)


def cfr_normalize(src: Path, dst: Path, *, fps: int, crf: int) -> None:
    """CFR encode: ``ffmpeg -i in -vf fps=<fps> -c:v libx264 -crf <crf> -preset fast -c:a copy``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-vf",
        f"fps={fps}",
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-preset",
        "fast",
        "-c:a",
        "copy",
        str(dst),
    ]
    log.info("running: %s", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError as e:
        raise IngestError("ffmpeg not found; install ffmpeg") from e
    except subprocess.CalledProcessError as e:
        err = (e.stderr or e.stdout or "").strip()
        raise IngestError(f"ffmpeg CFR failed: {err[-2000:]}") from e


def load_ingest_meta(out_dir: Path) -> dict[str, Any]:
    path = out_dir / "meta.json"
    if not path.is_file():
        raise IngestError(f"missing ingest meta: {path}")
    return json.loads(path.read_text(encoding="utf-8"))
