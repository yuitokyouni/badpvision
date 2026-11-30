"""M8 選手の検出・姿勢・追跡(SPEC 3.7)。

1. detect: keypointrcnn で約 target_hz Hz ごとに推論し、chunk_s 秒ごとのチャンクファイルに保存する(中断再開可)。
2. track:  足元点 → コート座標 → コート内ゲート → シードから前後方向に Hungarian 割り当て。
3. expand: 推論フレームの結果を全フレームへ線形補間(max_gap_s 以内)し、Savitzky–Golay で平滑化する。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter

from . import calib, courtmodel as cm
from .roster import Roster

log = logging.getLogger(__name__)

STAGE = "players"
KP_SHOULDERS = (5, 6)
KP_HIPS = (11, 12)
KP_ANKLES = (15, 16)
KP_KNEES = (13, 14)
HIST_BINS = (16, 8)  # 外観テンプレート: HSV の H × S ヒストグラム


class PlayersError(RuntimeError):
    pass


# ---------------------------------------------------------------- 検出


def pick_device():
    import torch

    if torch.cuda.is_available():
        dev = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")
    log.info("device: %s", dev)
    return dev


def load_model(weights: str | Path, device):
    import torch
    import torchvision

    p = Path(weights)
    if not p.is_file():
        raise PlayersError(
            f"重みファイルがありません: {p}\n"
            "torchvision の keypointrcnn_resnet50_fpn(COCO)の学習済み重みを配置してください(README 参照)。"
            "自動ダウンロードはしません。")
    m = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights=None, weights_backbone=None)
    m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    return m.eval().to(device)


def torso_hist(img_bgr: np.ndarray, kps: np.ndarray, box: np.ndarray, kp_thr: float) -> np.ndarray:
    """胴体領域(肩・腰キーポイントで囲む四角形)の HSV ヒストグラム(L1 正規化)。

    肩・腰の 4 点がそろわないときは bbox の上下中央 40% を胴体とみなす。
    """
    h, w = img_bgr.shape[:2]
    idx = [KP_SHOULDERS[0], KP_SHOULDERS[1], KP_HIPS[1], KP_HIPS[0]]
    mask = np.zeros((h, w), np.uint8)
    if np.all(kps[idx, 2] >= kp_thr):
        cv2.fillConvexPoly(mask, np.int32(np.round(kps[idx, :2])), 255)
    else:
        x0, y0, x1, y1 = box
        bh = y1 - y0
        cv2.rectangle(mask, (int(x0), int(y0 + 0.2 * bh)), (int(x1), int(y0 + 0.6 * bh)), 255, -1)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], mask, list(HIST_BINS), [0, 180, 0, 256]).ravel()
    s = hist.sum()
    return (hist / s if s > 0 else hist).astype(np.float32)


def sole_points(kps: np.ndarray, kp_thr: float, ratio: float) -> np.ndarray:
    """SPEC 3.7(v1.1): 左右の靴底点 (2, 2) px。作れない脚の行は NaN。

    足首を画像の下方向へ ratio × すね長(同じ脚の膝–足首の画素距離)だけ下げる。
    膝が無い脚は反対の脚のすね長を使う。
    """
    out = np.full((2, 2), np.nan)
    shank = [np.nan, np.nan]
    for i, (a, k) in enumerate(zip(KP_ANKLES, KP_KNEES)):
        if kps[a, 2] >= kp_thr and kps[k, 2] >= kp_thr:
            shank[i] = float(np.hypot(*(kps[k, :2] - kps[a, :2])))
    for i, a in enumerate(KP_ANKLES):
        if kps[a, 2] < kp_thr:
            continue
        L = shank[i] if np.isfinite(shank[i]) else shank[1 - i]
        if np.isfinite(L):
            out[i] = kps[a, :2] + np.array([0.0, ratio * L])
    return out


def bbox_foot(box: np.ndarray) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, box[3]], float)


def frame_step(fps: int, target_hz: float) -> int:
    return max(1, int(round(fps / float(target_hz))))


def chunk_frames(fps: int, chunk_s: float) -> int:
    return max(1, int(round(fps * float(chunk_s))))


def detect(video: Path, fps: int, F: int, cp: dict[str, Any], out_dir: Path,
           frame_range: tuple[int, int] | None = None) -> list[Path]:
    """推論してチャンクファイルを書く。完了済みチャンクは飛ばす(中断再開)。"""
    import torch

    step = frame_step(fps, cp["target_hz"])
    cf = chunk_frames(fps, cp["chunk_s"])
    f0, f1 = frame_range or (0, F)
    chunks = range(f0 // cf, (f1 - 1) // cf + 1)
    paths = [out_dir / f"chunk_{c:05d}.npz" for c in chunks]
    todo = [(c, p) for c, p in zip(chunks, paths) if not p.is_file()]
    if not todo:
        return paths
    dev = pick_device()
    model = load_model(cp["weights"], dev)
    use_amp = bool(cp.get("amp")) and dev.type == "cuda"
    cap = cv2.VideoCapture(str(video))
    for c, p in todo:
        a, b = max(c * cf, f0), min((c + 1) * cf, f1)
        want = [f for f in range(a, b) if f % step == 0]
        cap.set(cv2.CAP_PROP_POS_FRAMES, want[0] if want else a)
        cur = want[0] if want else a
        rec = {k: [] for k in ("frame", "box", "score", "kps", "hist")}
        for f in want:
            while cur < f:
                cap.grab()
                cur += 1
            ok, img = cap.read()
            cur += 1
            if not ok:
                raise PlayersError(f"フレーム {f} を読めません: {video}")
            x = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1])).permute(2, 0, 1).float().div(255).to(dev)
            with torch.inference_mode(), torch.autocast("cuda", enabled=use_amp):
                o = model([x])[0]
            sc = o["scores"].float().cpu().numpy()
            keep = sc >= float(cp["det_thr"])
            boxes = o["boxes"].float().cpu().numpy()[keep]
            kps = o["keypoints"].float().cpu().numpy()[keep]
            kps[:, :, 2] = o["keypoints_scores"].float().cpu().numpy()[keep]
            kps[:, :, 2] = 1.0 / (1.0 + np.exp(-kps[:, :, 2]))  # logit → 0–1
            for bx, s, kp in zip(boxes, sc[keep], kps):
                rec["frame"].append(f)
                rec["box"].append(bx)
                rec["score"].append(s)
                rec["kps"].append(kp)
                rec["hist"].append(torso_hist(img, kp, bx, float(cp["kp_thr"])))
        tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez_compressed(
            tmp, frames=np.array(want, np.int64),
            frame=np.array(rec["frame"], np.int64), box=np.array(rec["box"], np.float32).reshape(-1, 4),
            score=np.array(rec["score"], np.float32), kps=np.array(rec["kps"], np.float32).reshape(-1, 17, 3),
            hist=np.array(rec["hist"], np.float32).reshape(-1, int(np.prod(HIST_BINS))))
        tmp.replace(p)
        log.info("players: chunk %d (%d frames, %d dets) -> %s", c, len(want), len(rec["frame"]), p.name)
    cap.release()
    return paths


@dataclass
class Dets:
    frames: np.ndarray  # 推論したフレーム番号(昇順)
    frame: np.ndarray   # 検出ごとのフレーム番号
    box: np.ndarray
    score: np.ndarray
    kps: np.ndarray
    hist: np.ndarray


def load_dets(paths: list[Path]) -> Dets:
    zs = [np.load(p) for p in paths]
    cat = lambda k: np.concatenate([z[k] for z in zs])  # noqa: E731
    return Dets(cat("frames"), cat("frame"), cat("box"), cat("score"), cat("kps"), cat("hist"))


# ---------------------------------------------------------------- 追跡


def in_gate(xy: np.ndarray, cp: dict[str, Any]) -> np.ndarray:
    ms, mb = float(cp["margin_side"]), float(cp["margin_back"])
    return ((xy[:, 0] >= -ms) & (xy[:, 0] <= cm.WIDTH + ms)
            & (xy[:, 1] >= -mb) & (xy[:, 1] <= cm.LENGTH + mb))


@dataclass
class FrameDets:
    idx: np.ndarray      # Dets 内のインデックス
    foot_px: np.ndarray  # (m, 2, 2) 左右の靴底点(画素)。作れない脚は NaN
    feet: np.ndarray     # (m, 2, 2) 左右の靴底点(コート座標 m)
    xy: np.ndarray       # (m, 2) 選手の位置 = 靴底点のコート座標の平均


def feet_of(d: Dets, H: np.ndarray, cp: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """全検出の (靴底画素 (N,2,2), 靴底コート (N,2,2), 位置 (N,2))。

    靴底点が 1 点も作れない検出は bbox 下辺中点を両足の代わりに使う(SPEC 3.7)。
    """
    kp_thr, ratio = float(cp["kp_thr"]), float(cp["sole_ratio"])
    N = len(d.score)
    px = np.full((N, 2, 2), np.nan)
    for i in range(N):
        sp = sole_points(d.kps[i], kp_thr, ratio)
        if not np.isfinite(sp).any():
            sp = np.tile(bbox_foot(d.box[i]), (2, 1))
        px[i] = sp
    feet = np.full((N, 2, 2), np.nan)
    flat = px.reshape(-1, 2)
    ok = np.isfinite(flat[:, 0])
    if ok.any():
        f2 = feet.reshape(-1, 2)
        f2[ok] = calib.unproject(H, flat[ok])
        feet = f2.reshape(N, 2, 2)
    with np.errstate(invalid="ignore"):
        xy = np.nanmean(feet, axis=1) if N else np.zeros((0, 2))
    return px, feet, xy


def gated(d: Dets, H: np.ndarray, cp: dict[str, Any]) -> dict[int, FrameDets]:
    """推論フレームごとに、スコアとコート内ゲートを通った検出を返す。"""
    px, feet, xy = feet_of(d, H, cp)
    # カメラの後方(地平線より上)に写る点は射影が反転するため除外する
    w = (np.c_[np.nan_to_num(xy), np.ones(len(xy))] @ H.T)[:, 2] if len(xy) else np.zeros(0)
    ok = (d.score >= float(cp["det_thr"])) & np.isfinite(xy[:, 0]) & in_gate(np.nan_to_num(xy, nan=-1e9), cp) & (w > 0)
    out = {}
    for f in d.frames:
        sel = np.flatnonzero((d.frame == f) & ok)
        out[int(f)] = FrameDets(sel, px[sel], feet[sel], xy[sel])
    return out


def bhattacharyya(h1: np.ndarray, h2: np.ndarray) -> float:
    return float(cv2.compareHist(h1.astype(np.float32), h2.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))


def _seed_assign(fd: FrameDets, d: Dets, seed_pts: dict[int, tuple[float, float]]) -> dict[int, int]:
    """シード点(画像)に最も近い検出を各スロットに割り当てる(bbox 内なら距離 0)。"""
    slots = sorted(seed_pts)
    if len(fd.idx) == 0:
        return {}
    C = np.zeros((len(slots), len(fd.idx)))
    for i, s in enumerate(slots):
        u, v = seed_pts[s]
        for j, k in enumerate(fd.idx):
            x0, y0, x1, y1 = d.box[k]
            du = max(x0 - u, 0, u - x1)
            dv = max(y0 - v, 0, v - y1)
            C[i, j] = math.hypot(du, dv) + 1e-3 * math.hypot(u - (x0 + x1) / 2, v - (y0 + y1) / 2)
    r, c = linear_sum_assignment(C)
    return {slots[i]: int(fd.idx[j]) for i, j in zip(r, c)}


def _track_dir(frames: list[int], gd: dict[int, FrameDets], d: Dets, init: dict[int, int],
               slots: list[int], cp: dict[str, Any]) -> dict[int, dict[int, int]]:
    """frames の順に追跡する(frames[0] はシード時刻)。戻り値: frame -> {slot: det idx}。"""
    lam, max_cost = float(cp["lambda_app"]), float(cp["max_cost"])
    tmpl = {s: d.hist[init[s]] for s in init}
    pos0 = {s: gd[frames[0]].xy[list(gd[frames[0]].idx).index(init[s])] for s in init}
    last = {s: (0, pos0[s]) for s in init}        # (ステップ番号, 位置)
    vel = {s: np.zeros(2) for s in init}
    out = {frames[0]: dict(init)}
    for n, f in enumerate(frames[1:], start=1):
        fd = gd[f]
        act = [s for s in slots if s in last]
        res: dict[int, int] = {}
        if act and len(fd.idx):
            C = np.zeros((len(act), len(fd.idx)))
            for i, s in enumerate(act):
                k0, p0 = last[s]
                pred = p0 + vel[s] * (n - k0)
                dist = np.hypot(*(fd.xy - pred).T)
                app = np.array([bhattacharyya(tmpl[s], d.hist[k]) for k in fd.idx])
                C[i] = dist + lam * app
            r, c = linear_sum_assignment(C)
            for i, j in zip(r, c):
                if C[i, j] <= max_cost:
                    s = act[i]
                    k0, p0 = last[s]
                    p = fd.xy[j]
                    vel[s] = (p - p0) / (n - k0)
                    last[s] = (n, p)
                    res[s] = int(fd.idx[j])
        # 見失ったスロットは等速外挿を止める(外挿を続けると予測が離れ続けて二度と割り当たらない)
        for s in act:
            if s not in res:
                vel[s] = np.zeros(2)
        out[f] = res
    return out


@dataclass
class Track:
    frames: np.ndarray   # 推論フレーム
    det: np.ndarray      # (T, n) 検出インデックス、欠測 -1
    xy: np.ndarray       # (T, n, 2) コート座標、欠測 NaN
    px: np.ndarray       # (T, n, 2, 2) 左右の靴底点(画素)、欠測 NaN
    feet: np.ndarray     # (T, n, 2, 2) 左右の靴底点(コート座標)、欠測 NaN
    conf: np.ndarray     # (T, n)
    disagree: np.ndarray  # (T, n) 前後のシードからの追跡結果が食い違う


def track(d: Dets, H: np.ndarray, roster: Roster, cp: dict[str, Any], fps: int) -> Track:
    gd = gated(d, H, cp)
    frames = sorted(gd)
    if not frames:
        raise PlayersError("推論フレームがありません")
    fr = np.array(frames)
    slots = [p["slot"] for p in roster.players]
    n = len(slots)
    seed_f = []
    for sd in roster.seeds:
        f = int(fr[np.argmin(np.abs(fr - sd.t * fps))])
        init = _seed_assign(gd[f], d, sd.points)
        if len(init) < n:
            log.warning("seed t=%.2f: %d/%d スロットしか検出に結び付けられません", sd.t, len(init), n)
        seed_f.append((f, init))
    fwd: list[dict[int, dict[int, int]]] = []
    bwd: list[dict[int, dict[int, int]]] = []
    for i, (f, init) in enumerate(seed_f):
        nxt = seed_f[i + 1][0] if i + 1 < len(seed_f) else frames[-1] + 1
        prv = seed_f[i - 1][0] if i > 0 else frames[0] - 1
        fwd.append(_track_dir([g for g in frames if f <= g < nxt] if f < nxt else [f], gd, d, init, slots, cp))
        bwd.append(_track_dir([g for g in reversed(frames) if prv < g <= f], gd, d, init, slots, cp))
    T = len(frames)
    det = np.full((T, n), -1, np.int64)
    dis = np.zeros((T, n), bool)
    sf = [f for f, _ in seed_f]
    for t, f in enumerate(frames):
        # 直前のシードからの前向き結果と、直後のシードからの後ろ向き結果
        i_prev = max([i for i, s in enumerate(sf) if s <= f], default=None)
        i_next = min([i for i, s in enumerate(sf) if s >= f], default=None)
        a = fwd[i_prev].get(f) if i_prev is not None else None
        b = bwd[i_next].get(f) if i_next is not None else None
        if a is not None and b is not None:
            use = a if (f - sf[i_prev]) <= (sf[i_next] - f) else b
        else:
            use = a if a is not None else (b or {})
        for j, s in enumerate(slots):
            det[t, j] = use.get(s, -1)
            if a is not None and b is not None and a.get(s, -1) != b.get(s, -1):
                dis[t, j] = True
    # swaps: t 以降の 2 スロットを交換
    for sw in roster.swaps:
        i, j = slots.index(sw.slots[0]), slots.index(sw.slots[1])
        m = fr >= sw.t * fps
        det[m, i], det[m, j] = det[m, j].copy(), det[m, i].copy()
        dis[m, i], dis[m, j] = dis[m, j].copy(), dis[m, i].copy()
    xy = np.full((T, n, 2), np.nan)
    px = np.full((T, n, 2, 2), np.nan)
    feet = np.full((T, n, 2, 2), np.nan)
    conf = np.zeros((T, n))
    for t, f in enumerate(frames):
        fd = gd[f]
        lst = list(fd.idx)
        for j in range(n):
            k = det[t, j]
            if k >= 0:
                q = lst.index(k)
                xy[t, j] = fd.xy[q]
                px[t, j] = fd.foot_px[q]
                feet[t, j] = fd.feet[q]
                conf[t, j] = d.score[k]
    return Track(fr, det, xy, px, feet, conf, dis)


def expand(tr: Track, F: int, fps: int, cp: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """推論フレーム → 全フレーム。欠測 ≤ max_gap_s は線形補間、それ以外は NaN。

    戻り値: raw (F, n, 2), smooth (F, n, 2), conf (F, n)
    """
    n = tr.xy.shape[1]
    raw = np.full((F, n, 2), np.nan)
    conf = np.zeros((F, n))
    gap = float(cp["max_gap_s"]) * fps
    allf = np.arange(F)
    for j in range(n):
        ok = np.isfinite(tr.xy[:, j, 0])
        fo = tr.frames[ok]
        if len(fo) == 0:
            continue
        for c in range(2):
            raw[:, j, c] = np.interp(allf, fo, tr.xy[ok, j, c], left=np.nan, right=np.nan)
        # 観測点の間隔が gap を超える区間と、観測範囲外は NaN
        nxt = np.searchsorted(fo, allf, side="left")
        prv = nxt - 1
        has = (prv >= 0) & (nxt < len(fo))
        span = np.where(has, fo[np.clip(nxt, 0, len(fo) - 1)] - fo[np.clip(prv, 0, len(fo) - 1)], np.inf)
        exact = np.isin(allf, fo)
        bad = ~exact & ~(span <= gap)
        raw[bad, j] = np.nan
        near = np.clip(np.searchsorted(fo, allf), 0, len(fo) - 1)
        conf[:, j] = np.where(np.isfinite(raw[:, j, 0]), tr.conf[ok, j][near], 0.0)
    sm = raw.copy()
    win = int(cp["smooth_win"])
    if win % 2 == 0:
        win += 1
    for j in range(n):
        fin = np.isfinite(raw[:, j, 0])
        edges = np.flatnonzero(np.diff(np.r_[0, fin.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a >= win:
                sm[a:b, j] = savgol_filter(raw[a:b, j], win, 2, axis=0)
    return raw, sm, conf


# ---------------------------------------------------------------- QC: 俯瞰アニメーション

SLOT_COLORS = {0: (255, 170, 90), 1: (140, 255, 120), 2: (90, 180, 255), 3: (200, 120, 255)}  # BGR


def _txt(img, s, org, scale=0.5, col=(255, 255, 255), th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def render_topdown(video: Path, out_mp4: Path, tr: Track, sm: np.ndarray, H: np.ndarray, sigma_px: float,
                   labels: dict[int, str], fps: int, title: str, trail_s: float = 2.0,
                   frames: np.ndarray | None = None) -> Path:
    """左: 映像(足元点と名前)、右: 俯瞰図(位置・1σ 誤差楕円・軌跡)。推論フレームごとに 1 コマ。

    labels は ASCII(OpenCV は日本語を描けない)。
    """
    import subprocess
    import tempfile

    frames = tr.frames if frames is None else frames
    out_fps = fps / max(1, int(np.median(np.diff(frames)))) if len(frames) > 1 else fps
    vw, vh = 1280, 720
    sc = vw / 1920.0
    ph = vh
    ppm = (ph - 50) / (cm.LENGTH + 5.0)   # 俯瞰図は x, y 同じ縮尺
    pw = int((cm.WIDTH + 5.0) * ppm) + 60
    ox, oy = 2.5 * ppm + 10, ph - 25 - 2.5 * ppm

    def P(x, y):
        return (int(round(ox + x * ppm)), int(round(oy - y * ppm)))

    base = np.full((ph, pw, 3), (52, 60, 46), np.uint8)
    for a, b in cm.lines():
        cv2.line(base, P(*a), P(*b), (235, 235, 235), 1, cv2.LINE_AA)
    cv2.line(base, P(-0.3, cm.NET_Y), P(cm.WIDTH + 0.3, cm.NET_Y), (80, 200, 255), 2, cv2.LINE_AA)
    _txt(base, "NET", (P(cm.WIDTH + 0.4, cm.NET_Y)[0], P(0, cm.NET_Y)[1] + 5), 0.45, (80, 200, 255))
    lines_img = []
    for a, b in cm.lines():
        t = np.linspace(0, 1, 60)[:, None]
        lines_img.append(np.int32(np.round(calib.project(H, np.array(a) + t * (np.array(b) - np.array(a))) * sc)))
    tmp = Path(tempfile.mkdtemp()) / "raw.mp4"
    wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (vw + pw, max(vh, ph)))
    cap = cv2.VideoCapture(str(video))
    cur = -1
    trail_n = int(trail_s * fps)
    for f in frames:
        if f != cur + 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        cur = f
        if not ok:
            break
        v = cv2.resize(img, (vw, vh), interpolation=cv2.INTER_AREA)
        for pl in lines_img:
            cv2.polylines(v, [pl], False, (255, 0, 255), 1, cv2.LINE_AA)
        pan = base.copy()
        for j, (slot, lab) in enumerate(labels.items()):
            col = SLOT_COLORS.get(slot, (255, 255, 255))
            seg = sm[max(0, f - trail_n):f + 1, j]
            seg = seg[np.isfinite(seg[:, 0])]
            if len(seg) > 1:
                cv2.polylines(pan, [np.int32([P(*q) for q in seg])], False, col, 2, cv2.LINE_AA)
            q = sm[f, j]
            t = np.searchsorted(tr.frames, f)
            t = min(t, len(tr.frames) - 1)
            if np.isfinite(q[0]):
                cov = calib.error_cov(H, [q], sigma_px)[0]
                if np.all(np.isfinite(cov)):
                    # 1σ 楕円の輪郭点をコート座標で作って写す
                    w_, V = np.linalg.eigh(cov)
                    th = np.linspace(0, 2 * np.pi, 48)
                    ring = q + (V @ (np.sqrt(np.maximum(w_, 0))[:, None] * np.vstack([np.cos(th), np.sin(th)]))).T
                    ring[:, 1] = np.clip(ring[:, 1], -3.0, cm.LENGTH + 3.0)
                    ov = pan.copy()
                    cv2.fillPoly(ov, [np.int32([P(*r) for r in ring])], col, cv2.LINE_AA)
                    pan = cv2.addWeighted(ov, 0.25, pan, 0.75, 0)
                    cv2.polylines(pan, [np.int32([P(*r) for r in ring])], True, col, 1, cv2.LINE_AA)
                c = P(*q)
                cv2.circle(pan, c, 7, col, -1, cv2.LINE_AA)
                cv2.circle(pan, c, 7, (0, 0, 0), 1, cv2.LINE_AA)
                _txt(pan, lab, (c[0] + 10, c[1] + 5), 0.45, col)
                if tr.disagree[t, j]:
                    cv2.circle(pan, c, 11, (0, 0, 255), 2, cv2.LINE_AA)
            if tr.frames[t] == f:
                # 観測した左右の靴底点(映像と俯瞰図の両方に小さく描く)
                for ft in tr.feet[t, j]:
                    if np.isfinite(ft[0]):
                        cv2.circle(pan, P(*ft), 3, col, 1, cv2.LINE_AA)
                pts = [p for p in tr.px[t, j] if np.isfinite(p[0])]
                for p in pts:
                    cv2.circle(v, (int(p[0] * sc), int(p[1] * sc)), 4, col, -1, cv2.LINE_AA)
                if pts:
                    m = np.mean(pts, 0)
                    _txt(v, lab, (int(m[0] * sc) + 8, int(m[1] * sc) - 8), 0.45, col)
        _txt(v, f"t={f / fps:7.2f}s  f={f}", (10, vh - 12), 0.55)
        _txt(pan, "ellipse = 1 sigma position error", (10, ph - 10), 0.4, (220, 220, 220))
        canvas = np.zeros((max(vh, ph), vw + pw, 3), np.uint8)
        canvas[:vh, :vw] = v
        canvas[:ph, vw:] = pan
        _txt(canvas, title, (10, 22), 0.55)
        wr.write(canvas)
    wr.release()
    cap.release()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt",
                        "yuv420p", "-crf", "23", "-preset", "fast", "-movflags", "+faststart", str(out_mp4)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise PlayersError(f"ffmpeg 失敗: {r.stderr.strip()}")
    return out_mp4


# ---------------------------------------------------------------- ステージ


def errors_for(H: np.ndarray, xy: np.ndarray, sigma_px: float) -> np.ndarray:
    """(F, n, 2) → (F, n) の位置誤差(m)。欠測は NaN(sidecar での表現は TODO.md Q6)。"""
    F, n, _ = xy.shape
    flat = xy.reshape(-1, 2)
    out = np.full(len(flat), np.nan)
    ok = np.isfinite(flat[:, 0])
    if ok.any():
        out[ok] = calib.error_m(H, flat[ok], sigma_px)
    return out.reshape(F, n)


def run(video: str | Path, cfg: dict[str, Any], force: bool = False,
        roster_path: str | Path | None = None, qc_dir: str | Path = "docs/qc") -> Path:
    from . import cache, ingest
    from . import roster as roster_mod

    src = Path(video)
    vh = cache.video_hash(src)
    vid = ingest.video_id_of(src)
    meta, vpath = ingest.load_meta(cfg, vh)
    cres, _ = calib.load_result(cfg, vh)
    rp = Path(roster_path) if roster_path else src.parent / f"{vid}.roster.yaml"
    ros = roster_mod.load(rp)
    cp = dict(cfg["players"])
    stage = cache.Stage(cache.work_root(cfg), vh, STAGE, cp,
                        inputs={"video": vh, "roster": cache.file_sha256(rp)[:12]},
                        deps={"ingest": cache.config_hash(dict(cfg["ingest"])),
                              "calib": cache.config_hash(dict(cfg["calib"]))})
    out = stage.dir / "players.npz"
    if not stage.prepare(force=force):
        return out
    # 検出チャンクは roster に依存しないので、roster を直しても再推論しない場所に置く
    det_dir = cache.work_root(cfg) / vh / "players_det" / cache.config_hash(
        {k: cp[k] for k in ("weights", "target_hz", "chunk_s", "det_thr", "kp_thr")})
    det_dir.mkdir(parents=True, exist_ok=True)
    d = load_dets(detect(vpath, meta.fps, meta.F, cp, det_dir))
    tr = track(d, cres.H, ros, cp, meta.fps)
    raw, sm, conf = expand(tr, meta.F, meta.fps, cp)
    err = errors_for(cres.H, sm, cres.sigma_px)
    np.savez_compressed(out, frames=tr.frames, det=tr.det, xy=tr.xy, px=tr.px, conf_t=tr.conf,
                        disagree=tr.disagree, raw=raw, smooth=sm, conf=conf, err=err)
    labels = {p["slot"]: f"{p['slot']}:{p['team']}" for p in ros.players}
    render_topdown(vpath, Path(qc_dir) / f"{vid}_topdown.mp4", tr, sm, cres.H, cres.sigma_px, labels,
                   meta.fps, f"players  video_hash={vh}")
    stage.commit(extra={"video_id": vid, "n_disagree": int(tr.disagree.sum())})
    log.info("players: %d 推論フレーム、欠測率 %.1f%%、食い違い %d", len(tr.frames),
             100 * float((tr.det < 0).mean()), int(tr.disagree.sum()))
    return out
