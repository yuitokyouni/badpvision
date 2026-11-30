"""L0 取込(SPEC 3.4 / M1)。

ハッシュ計算 → 回転・HDR 判定 → CFR 化 → メタ抽出(fps, W, H, dur, color_transfer)→ work 配置 → manifest。
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import unicodedata
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from . import cache

log = logging.getLogger(__name__)

STAGE = "ingest"
VIDEO_NAME = "video.mp4"
META_NAME = "meta.json"
HDR_TRANSFERS = ("arib-std-b67", "smpte2084")  # HLG, PQ
HDR_POLICIES = ("error", "tonemap")


class IngestError(RuntimeError):
    pass


@dataclass
class VideoMeta:
    video_id: str
    video_hash: str
    src: str
    fps: int
    W: int
    H: int
    dur: float
    F: int
    color_transfer: str
    src_fps_nominal: float
    src_codec: str
    src_W: int
    src_H: int
    src_rotation: float
    src_color_transfer: str
    hdr: bool
    tonemapped: bool
    has_audio: bool


def video_id_of(path: str | Path) -> str:
    # macOS 由来のファイル名は NFD のことがあるため NFC に正規化する
    return unicodedata.normalize("NFC", Path(path).stem)


def _need(tool: str) -> str:
    p = shutil.which(tool)
    if p is None:
        raise IngestError(f"{tool} が見つかりません。システムに ffmpeg をインストールしてください(README 参照)。")
    return p


def ffprobe(path: str | Path, count_frames: bool = False) -> dict[str, Any]:
    cmd = [_need("ffprobe"), "-v", "error", "-print_format", "json", "-show_format", "-show_streams"]
    if count_frames:
        cmd += ["-count_packets"]
    cmd.append(str(path))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise IngestError(f"ffprobe 失敗: {path}\n{r.stderr.strip()}")
    return json.loads(r.stdout)


def _video_stream(probe: dict[str, Any]) -> dict[str, Any]:
    for s in probe.get("streams", []):
        if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic"):
            return s
    raise IngestError("映像ストリームがありません")


def _rate(s: str | None) -> float:
    if not s or s in ("0/0", "0"):
        return 0.0
    return float(Fraction(s))


def nominal_fps(vs: dict[str, Any]) -> float:
    """公称 fps。r_frame_rate を優先し、無効なら avg_frame_rate。"""
    f = _rate(vs.get("r_frame_rate"))
    if f <= 0 or f > 1000:
        f = _rate(vs.get("avg_frame_rate"))
    if f <= 0:
        raise IngestError("fps をメタデータから判定できません")
    return f


def target_fps(nominal: float) -> int:
    """公称値を 30 または 60 に丸める(近い方。中点 45 以上は 60)。"""
    return 60 if nominal >= 45 else 30


def rotation(vs: dict[str, Any]) -> float:
    for sd in vs.get("side_data_list", []) or []:
        if "rotation" in sd:
            return float(sd["rotation"])
    rot = vs.get("tags", {}).get("rotate")
    return float(rot) if rot is not None else 0.0


def hdr_message(path: Path, transfer: str) -> str:
    kind = "HLG" if transfer == "arib-std-b67" else "PQ"
    return (
        f"HDR 動画です({kind}, color_transfer={transfer}): {path.name}\n"
        "HDR のままでは色の閾値(ライン色・選手の外観ヒストグラム)が狂うため停止しました。\n"
        "次のいずれかを行ってください:\n"
        "  1. HDR 撮影をオフにして撮り直す(iPhone: 設定 > カメラ > ビデオ撮影 > HDR ビデオ をオフ)\n"
        "  2. 写真アプリ等で SDR として書き出し直す\n"
        "  3. 設定で ingest.hdr_policy: tonemap とし、ingest.tonemap_vf にトーンマップの filter 文字列を指定する"
    )


def _check_policy(cfg_ing: dict[str, Any]) -> None:
    pol = cfg_ing.get("hdr_policy")
    if pol not in HDR_POLICIES:
        raise IngestError(f"ingest.hdr_policy は {HDR_POLICIES} のいずれか(実際 {pol!r})")


def build_cmd(src: Path, dst: Path, fps: int, crf: int, tonemap_vf: str | None) -> list[str]:
    vf = f"fps={fps}" if not tonemap_vf else f"{tonemap_vf},fps={fps}"
    return [
        _need("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", str(src), "-vf", vf,
        "-c:v", "libx264", "-crf", str(crf), "-preset", "fast", "-c:a", "copy",
        str(dst),
    ]


def run(video: str | Path, cfg: dict[str, Any], force: bool = False) -> VideoMeta:
    src = Path(video)
    if not src.is_file():
        raise IngestError(f"動画がありません: {src}")
    ci = cfg["ingest"]
    _check_policy(ci)

    log.info("hash: %s", src.name)
    vh = cache.video_hash(src)
    vid = video_id_of(src)

    probe = ffprobe(src)
    vs = _video_stream(probe)
    transfer = vs.get("color_transfer", "") or ""
    hdr = transfer in HDR_TRANSFERS
    tonemap_vf: str | None = None
    if hdr:
        if ci["hdr_policy"] == "error":
            raise IngestError(hdr_message(src, transfer))
        tonemap_vf = (ci.get("tonemap_vf") or "").strip()
        if not tonemap_vf:
            raise IngestError("ingest.hdr_policy: tonemap ですが ingest.tonemap_vf が空です")

    stage = cache.Stage(cache.work_root(cfg), vh, STAGE, dict(ci), inputs={"video": vh})
    meta_path = stage.dir / META_NAME
    if not stage.prepare(force=force):
        log.info("ingest: キャッシュを再利用 (%s)", stage.dir)
        return VideoMeta(**json.loads(meta_path.read_text(encoding="utf-8")))

    nom = nominal_fps(vs)
    fps = target_fps(nom)
    dst = stage.dir / VIDEO_NAME
    cmd = build_cmd(src, dst, fps, int(ci["crf"]), tonemap_vf)
    log.info("CFR 化: %.3f fps -> %d fps%s", nom, fps, "(トーンマップ適用)" if tonemap_vf else "")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise IngestError(f"ffmpeg 失敗 (rc={r.returncode}):\n{r.stderr.strip()}")

    out = ffprobe(dst, count_frames=True)
    ovs = _video_stream(out)
    ofps = nominal_fps(ovs)
    if abs(ofps - fps) > 1e-6:
        raise IngestError(f"CFR 化後の fps が {ofps} で、目標 {fps} と一致しません")
    F = int(ovs.get("nb_read_packets") or ovs.get("nb_frames") or 0)
    if F <= 0:
        raise IngestError("CFR 化後のフレーム数を取得できません")
    meta = VideoMeta(
        video_id=vid,
        video_hash=vh,
        src=str(src.resolve()),
        fps=fps,
        W=int(ovs["width"]),
        H=int(ovs["height"]),
        dur=F / fps,  # t = frame / fps に固定(SPEC 3.4)
        F=F,
        color_transfer=ovs.get("color_transfer", "") or "",
        src_fps_nominal=nom,
        src_codec=vs.get("codec_name", ""),
        src_W=int(vs["width"]),
        src_H=int(vs["height"]),
        src_rotation=rotation(vs),
        src_color_transfer=transfer,
        hdr=hdr,
        tonemapped=bool(tonemap_vf),
        has_audio=any(s.get("codec_type") == "audio" for s in out.get("streams", [])),
    )
    meta_path.write_text(json.dumps(asdict(meta), ensure_ascii=False, indent=2), encoding="utf-8")
    stage.commit(extra={"video_id": vid, "ffmpeg": cmd[1:]})
    log.info("ingest 完了: %s (%dx%d, %d fps, %d frames, %.2f s)", stage.dir, meta.W, meta.H, fps, F, meta.dur)
    return meta


def load_meta(cfg: dict[str, Any], vhash: str) -> tuple[VideoMeta, Path]:
    """完了済み ingest 出力のメタと動画パス(下流ステージ用)。"""
    stage = cache.Stage(cache.work_root(cfg), vhash, STAGE, dict(cfg["ingest"]), inputs={"video": vhash})
    if not stage.is_fresh():
        raise IngestError(f"ingest が未実行です(video_hash={vhash})。先に `rallycv ingest` を実行してください。")
    meta = VideoMeta(**json.loads((stage.dir / META_NAME).read_text(encoding="utf-8")))
    return meta, stage.dir / VIDEO_NAME
