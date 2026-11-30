"""M7 キャリブレーション(ホモグラフィ・精度マップ, SPEC 3.6)。

H はコート座標(m)→ 画像ピクセルの 3x3(h33=1)。
位置誤差は、画素誤差 sigma_px(等方)を画像→コート写像 g = H⁻¹ のヤコビアン J で伝播させて求める:
  共分散 Σ = sigma_px² · J Jᵀ、err_m = sigma_px · sqrt(λ_max(J Jᵀ))(1σ の長軸)。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import cache, courtmodel as cm

log = logging.getLogger(__name__)

STAGE = "calib"
GRID_STEP_M = 0.25  # SPEC 3.6 の 0.25 m 格子
RESULT_NAME = "calib.json"
ERRMAP_NAME = "errmap.npz"


class CalibError(RuntimeError):
    pass


@dataclass
class Points:
    names: list[str]
    court: np.ndarray  # (N, 2) m
    image: np.ndarray  # (N, 2) px
    check: np.ndarray  # (N,) bool
    t: float = 0.0
    video_hash: str = ""

    @property
    def fit(self) -> np.ndarray:
        return ~self.check


@dataclass
class Result:
    H: np.ndarray
    names: list[str]
    check: np.ndarray
    reproj_px: np.ndarray        # 全点(check 含む)の再投影誤差
    loo_px: np.ndarray           # fit 点のみ有効(check 点は NaN)
    rms_px: float
    loo_rms_px: float
    cond: float
    sigma_px: float
    xs: np.ndarray               # 精度マップ格子
    ys: np.ndarray
    err_m: np.ndarray            # (len(ys), len(xs))
    err_m_side0: float
    err_m_side1: float
    low_precision: list[int]
    problems: list[str] = field(default_factory=list)
    problems_en: list[str] = field(default_factory=list)  # QC 画像用(OpenCV は日本語を描けない)

    def meta(self) -> dict[str, Any]:
        """sidecar meta.calib(SPEC 3.1)。"""
        return {
            "n_pts": int(self.fit_count),
            "rms_px": round(float(self.rms_px), 3),
            "loo_rms_px": round(float(self.loo_rms_px), 3),
            "sigma_px": float(self.sigma_px),
            "err_m_side0": round(float(self.err_m_side0), 3),
            "err_m_side1": round(float(self.err_m_side1), 3),
            "low_precision": list(self.low_precision),
        }

    @property
    def fit_count(self) -> int:
        return int((~self.check).sum())

    def H_list(self) -> list[float]:
        return [float(a) for a in self.H.reshape(-1)]


# ---------------------------------------------------------------- 入力


def load_points(path: str | Path) -> Points:
    p = Path(path)
    if not p.is_file():
        raise CalibError(f"calib.json がありません: {p}(tools/calib/calib_v1.html で作成して data/raw/ に置いてください)")
    d = json.loads(p.read_text(encoding="utf-8"))
    names, court, img, chk = [], [], [], []
    for i, q in enumerate(d.get("points", [])):
        n = q.get("name")
        if n not in cm.INTERSECTIONS:
            raise CalibError(f"points[{i}]: 未知の交点名 {n!r}(courtmodel.INTERSECTIONS を参照)")
        if n in names:
            raise CalibError(f"points[{i}]: 交点名 {n!r} が重複しています")
        u, v = q.get("u"), q.get("v")
        if not all(isinstance(a, (int, float)) and np.isfinite(a) for a in (u, v)):
            raise CalibError(f"points[{i}] ({n}): u, v が数値ではありません")
        names.append(n)
        court.append(cm.INTERSECTIONS[n])
        img.append((float(u), float(v)))
        chk.append(bool(q.get("check", False)))
    return Points(names, np.array(court, float).reshape(-1, 2), np.array(img, float).reshape(-1, 2),
                  np.array(chk, bool), float(d.get("t", 0.0)), str(d.get("video_hash", "")))


def check_layout(pts: Points, min_pts: int, en: list[str] | None = None) -> list[str]:
    """SPEC 3.6 手順 1。ポスト根元は y=6.70 扱いで、どちらのサイドにも数えない。"""
    probs = []
    en = [] if en is None else en
    fy = pts.court[pts.fit, 1]
    n = int(pts.fit.sum())
    if n < min_pts:
        probs.append(f"フィットに使う点が {n} 点です(calib.min_pts = {min_pts} 点以上必要)")
        en.append(f"fit points {n} < min_pts {min_pts}")
    n0, n1 = int((fy < cm.NET_Y).sum()), int((fy > cm.NET_Y).sum())
    if n0 < 2:
        probs.append(f"手前ハーフ(y<6.70)の点が {n0} 点です(2 点以上必要)")
        en.append(f"near half (y<6.70) has {n0} points (need >= 2)")
    if n1 < 2:
        probs.append(f"奥ハーフ(y>6.70)の点が {n1} 点です(2 点以上必要。無いと奥側は外挿になる)")
        en.append(f"far half (y>6.70) has {n1} points (need >= 2; far side is EXTRAPOLATED)")
    return probs


# ---------------------------------------------------------------- 幾何


def solve_h(court: np.ndarray, image: np.ndarray) -> np.ndarray:
    H, _ = cv2.findHomography(court.astype(np.float64), image.astype(np.float64), method=0)
    if H is None or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-12:
        raise CalibError("ホモグラフィを解けません(点の配置が退化しています)")
    return H / H[2, 2]


def project(H: np.ndarray, xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, float).reshape(-1, 2)
    p = np.c_[xy, np.ones(len(xy))] @ H.T
    return p[:, :2] / p[:, 2:3]


def unproject(H: np.ndarray, uv: np.ndarray) -> np.ndarray:
    return project(np.linalg.inv(H), uv)


def _hartley(P: np.ndarray) -> np.ndarray:
    c = P.mean(0)
    s = np.sqrt(2) / max(np.sqrt(((P - c) ** 2).sum(1)).mean(), 1e-12)
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def dlt_cond(court: np.ndarray, image: np.ndarray) -> float:
    """Hartley 正規化した DLT 係数行列の条件数 σ1/σ8。

    H の自由度は 8 なので、σ9 は(ノイズが無ければ)0 になる。σ8 が 0 に近いほど解が一意に定まらない
    (共線に近い配置)。正規化により座標の単位(m と px)の違いに依存しない。
    """
    T1, T2 = _hartley(court), _hartley(image)
    a = np.c_[court, np.ones(len(court))] @ T1.T
    b = np.c_[image, np.ones(len(image))] @ T2.T
    rows = []
    for (x, y, w), (u, v, s) in zip(a, b):
        rows.append([0, 0, 0, -s * x, -s * y, -s * w, v * x, v * y, v * w])
        rows.append([s * x, s * y, s * w, 0, 0, 0, -u * x, -u * y, -u * w])
    sv = np.linalg.svd(np.array(rows), compute_uv=False)
    if len(sv) < 8 or sv[7] <= 0:
        return float("inf")
    return float(sv[0] / sv[7])


def jac_court_to_image(H: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """(N,2,2) d(u,v)/d(x,y)。"""
    xy = np.asarray(xy, float).reshape(-1, 2)
    p = np.c_[xy, np.ones(len(xy))] @ H.T
    w = p[:, 2]
    J = np.empty((len(xy), 2, 2))
    for r in range(2):
        for c in range(2):
            J[:, r, c] = (H[r, c] * w - p[:, r] * H[2, c]) / w**2
    return J


def error_cov(H: np.ndarray, xy: np.ndarray, sigma_px: float) -> np.ndarray:
    """(N,2,2) コート座標での位置誤差の共分散(m²)。カメラの後方に写る点は inf。"""
    xy = np.asarray(xy, float).reshape(-1, 2)
    w = (np.c_[xy, np.ones(len(xy))] @ H.T)[:, 2]
    Jh = jac_court_to_image(H, xy)
    cov = np.full((len(xy), 2, 2), np.inf)
    ok = (w > 0) & (np.abs(np.linalg.det(Jh)) > 1e-12)
    if ok.any():
        Jg = np.linalg.inv(Jh[ok])  # 画像→コート写像のヤコビアン(逆関数定理)
        cov[ok] = sigma_px**2 * Jg @ np.transpose(Jg, (0, 2, 1))
    return cov


def error_m(H: np.ndarray, xy: np.ndarray, sigma_px: float) -> np.ndarray:
    cov = error_cov(H, xy, sigma_px)
    out = np.full(len(cov), np.inf)
    ok = np.all(np.isfinite(cov), axis=(1, 2))
    if ok.any():
        out[ok] = np.sqrt(np.linalg.eigvalsh(cov[ok])[:, -1])
    return out


def precision_map(H: np.ndarray, sigma_px: float, step: float = GRID_STEP_M):
    xs = np.round(np.arange(0.0, cm.WIDTH + 1e-9, step), 6)
    ys = np.round(np.arange(0.0, cm.LENGTH + 1e-9, step), 6)
    X, Y = np.meshgrid(xs, ys)
    e = error_m(H, np.c_[X.ravel(), Y.ravel()], sigma_px).reshape(X.shape)
    return xs, ys, e


def calibrate(pts: Points, cfg_c: dict[str, Any], enforce: bool = True) -> Result:
    """SPEC 3.6 手順 1–4。enforce=False は検査に落ちても計算を続け、problems に記録する(QC 用)。"""
    en: list[str] = []
    probs = check_layout(pts, int(cfg_c["min_pts"]), en)
    if probs and enforce:
        raise CalibError("キャリブレーション点の条件を満たしません:\n  " + "\n  ".join(probs))
    fit = pts.fit
    if fit.sum() < 4:
        raise CalibError("フィットに使う点が 4 点未満のため H を解けません")
    src, dst = pts.court[fit], pts.image[fit]
    cond = dlt_cond(src, dst)
    if cond > float(cfg_c["max_cond"]):
        msg = f"点の配置が共線に近く、条件数 {cond:.3g} が calib.max_cond = {cfg_c['max_cond']:.3g} を超えます"
        if enforce:
            raise CalibError(msg)
        probs.append(msg)
        en.append(f"near-collinear layout: cond {cond:.3g} > max_cond")
    H = solve_h(src, dst)
    reproj = np.hypot(*(project(H, pts.court) - pts.image).T)
    loo = np.full(len(pts.names), np.nan)
    idx = np.flatnonzero(fit)
    if len(idx) >= 5:
        for i in idx:
            keep = idx[idx != i]
            Hi = solve_h(pts.court[keep], pts.image[keep])
            loo[i] = float(np.hypot(*(project(Hi, pts.court[i:i + 1]) - pts.image[i:i + 1]).ravel()))
    rms = float(np.sqrt(np.mean(reproj[fit] ** 2)))
    loo_rms = float(np.sqrt(np.nanmean(loo[fit] ** 2))) if np.isfinite(loo[fit]).any() else float("inf")
    worst = [pts.names[i] for i in np.argsort(-np.nan_to_num(loo, nan=-1))[:3] if np.isfinite(loo[i])]
    for k, val, lim in (("rms_px", rms, cfg_c["max_rms_px"]), ("loo_rms_px", loo_rms, cfg_c["max_loo_rms_px"])):
        if val > float(lim):
            msg = f"{k} = {val:.2f} px が上限 {lim} px を超えます(LOO 誤差の大きい点: {', '.join(worst)})"
            if enforce:
                raise CalibError(msg)
            probs.append(msg)
            en.append(f"{k} {val:.2f} px > {lim} px (worst LOO: {', '.join(worst)})")
    sigma = float(cfg_c["sigma_px"])
    xs, ys, e = precision_map(H, sigma)
    Y = np.broadcast_to(ys[:, None], e.shape)
    e0 = float(np.mean(e[Y < cm.NET_Y]))
    e1 = float(np.mean(e[Y > cm.NET_Y]))
    low = [s for s, v in ((0, e0), (1, e1)) if not v <= float(cfg_c["max_err_m"])]
    return Result(H, list(pts.names), pts.check.copy(), reproj, loo, rms, loo_rms, cond, sigma,
                  xs, ys, e, e0, e1, low, probs, en)


# ---------------------------------------------------------------- QC 画像


def _colormap(v: np.ndarray, vmax: float) -> np.ndarray:
    """誤差(m)→ BGR。0 = 緑、max_err_m 付近 = 黄、vmax 以上 = 赤。"""
    t = np.clip(np.nan_to_num(v / vmax, nan=1.0, posinf=1.0), 0, 1)
    g = (255 * np.clip(2 - 2 * t, 0, 1)).astype(np.uint8)
    r = (255 * np.clip(2 * t, 0, 1)).astype(np.uint8)
    return np.stack([np.zeros_like(g), g, r], -1)


def _txt(img, s, org, scale=0.5, col=(255, 255, 255), th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def ellipse_axes(cov: np.ndarray) -> tuple[float, float, float]:
    """2x2 共分散 → (長軸 1σ, 短軸 1σ, 長軸の角度 rad)。"""
    w, V = np.linalg.eigh(cov)
    return float(np.sqrt(w[1])), float(np.sqrt(w[0])), float(np.arctan2(V[1, 1], V[0, 1]))


def render_qc(frame: np.ndarray, res: Result, pts: Points, cfg_c: dict[str, Any], title: str) -> np.ndarray:
    """左: 映像 + コートモデル + 点ごとの誤差 + 精度マップ、右: 俯瞰の精度マップと誤差楕円。"""
    H, sig, vmax = res.H, res.sigma_px, 4 * float(cfg_c["max_err_m"])
    img = frame.copy()
    h_img, w_img = img.shape[:2]
    # 精度マップを床面に半透明で重ねる
    over = img.copy()
    step = res.xs[1] - res.xs[0]
    cols = _colormap(res.err_m, vmax)
    for j, y in enumerate(res.ys[:-1]):
        for i, x in enumerate(res.xs[:-1]):
            q = project(H, [(x, y), (x + step, y), (x + step, y + step), (x, y + step)])
            if np.all(np.isfinite(q)) and np.abs(q).max() < 1e5:
                cv2.fillConvexPoly(over, np.int32(np.round(q)), cols[j, i].tolist(), cv2.LINE_AA)
    img = cv2.addWeighted(over, 0.3, img, 0.7, 0)
    for a, b in cm.lines():
        t = np.linspace(0, 1, 80)[:, None]
        q = project(H, np.array(a) + t * (np.array(b) - np.array(a)))
        cv2.polylines(img, [np.int32(np.round(q))], False, (255, 0, 255), 1, cv2.LINE_AA)
    for k, n in enumerate(res.names):
        u, v = pts.image[k]
        pu, pv = project(H, pts.court[k:k + 1])[0]
        chk = bool(res.check[k])
        col = (255, 255, 0) if chk else (0, 255, 0)
        cv2.circle(img, (int(round(u)), int(round(v))), 4, col, 1, cv2.LINE_AA)
        cv2.drawMarker(img, (int(round(pu)), int(round(pv))), (0, 0, 255), cv2.MARKER_CROSS, 8, 1)
        lab = f"{n} {res.reproj_px[k]:.1f}px" + (" [check]" if chk else
                                                  (f" loo {res.loo_px[k]:.1f}" if np.isfinite(res.loo_px[k]) else ""))
        _txt(img, lab, (int(u) + 6, int(v) - 6 - 12 * (k % 3)), 0.42, col)
    # 俯瞰パネル
    ppm = (h_img - 120) / (cm.LENGTH + 3.0)
    pw = int(ppm * (cm.WIDTH + 3.0)) + 260
    pan = np.full((h_img, pw, 3), 32, np.uint8)
    ox, oy = 1.5 * ppm + 20, h_img - 60 - 1.5 * ppm

    def P(x, y):
        return (int(round(ox + x * ppm)), int(round(oy - y * ppm)))

    for j, y in enumerate(res.ys[:-1]):
        for i, x in enumerate(res.xs[:-1]):
            cv2.rectangle(pan, P(x, y + step), P(x + step, y), cols[j, i].tolist(), -1)
    for a, b in cm.lines():
        cv2.line(pan, P(*a), P(*b), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(pan, P(-0.3, cm.NET_Y), P(cm.WIDTH + 0.3, cm.NET_Y), (80, 200, 255), 2, cv2.LINE_AA)
    for y in np.arange(1.0, cm.LENGTH, 2.0):
        for x in (1.0, 3.05, 5.1):
            cov = error_cov(H, [(x, y)], sig)[0]
            if not np.all(np.isfinite(cov)):
                continue
            a1, a2, ang = ellipse_axes(cov)
            a1, a2 = min(a1, 6.0), min(a2, 6.0)
            cv2.ellipse(pan, P(x, y), (max(1, int(a1 * ppm)), max(1, int(a2 * ppm))),
                        -np.degrees(ang), 0, 360, (255, 255, 255), 1, cv2.LINE_AA)
    for k, n in enumerate(res.names):
        cv2.circle(pan, P(*pts.court[k]), 4, (255, 255, 0) if res.check[k] else (0, 255, 0), -1)
    tx = int(ox + cm.WIDTH * ppm + 1.6 * ppm)
    lines = [
        f"fit {res.fit_count} pts / check {int(res.check.sum())} pts",
        f"rms {res.rms_px:.2f} px  loo {res.loo_rms_px:.2f} px",
        f"cond {res.cond:.3g}",
        f"sigma {sig:g} px",
        f"err side0 {res.err_m_side0:.2f} m",
        f"err side1 {res.err_m_side1:.2f} m",
        f"low_precision {res.low_precision}",
        "ellipse = 1 sigma",
        f"color: green 0 -> red {vmax:g} m",
    ]
    for i, s in enumerate(lines):
        _txt(pan, s, (min(tx, pw - 250), 40 + 24 * i), 0.5)
    out = np.concatenate([img, pan], 1)
    _txt(out, title, (12, 28), 0.7, (255, 255, 255), 2)
    for i, s in enumerate(res.problems_en):
        _txt(out, "! " + s, (12, 58 + 22 * i), 0.55, (80, 80, 255))
    return out


def read_frame(video: Path, t: float, fps: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise CalibError(f"フレームを読めません: {video} t={t}")
    return f


# ---------------------------------------------------------------- ステージ


def run(video: str | Path, cfg: dict[str, Any], force: bool = False,
        calib_json: str | Path | None = None, qc_dir: str | Path = "docs/qc") -> Result:
    from . import ingest

    src = Path(video)
    vh = cache.video_hash(src)
    vid = ingest.video_id_of(src)
    meta, vpath = ingest.load_meta(cfg, vh)
    cj = Path(calib_json) if calib_json else src.parent / f"{vid}.calib.json"
    pts = load_points(cj)
    if pts.video_hash and pts.video_hash != vh:
        raise CalibError(f"calib.json の video_hash {pts.video_hash} が動画 {vh} と一致しません")
    cc = dict(cfg["calib"])
    stage = cache.Stage(cache.work_root(cfg), vh, STAGE, cc,
                        inputs={"video": vh, "calib_json": cache.file_sha256(cj)[:12]},
                        deps={"ingest": cache.config_hash(dict(cfg["ingest"]))})
    if not stage.prepare(force=force):
        return load_result(cfg, vh)[0]
    res = calibrate(pts, cc, enforce=True)
    (stage.dir / RESULT_NAME).write_text(json.dumps({
        "H_court": res.H_list(), "calib": res.meta(), "cond": res.cond,
        "points": [{"name": n, "check": bool(c), "reproj_px": float(r),
                    "loo_px": None if not np.isfinite(lo) else float(lo)}
                   for n, c, r, lo in zip(res.names, res.check, res.reproj_px, res.loo_px)],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(stage.dir / ERRMAP_NAME, xs=res.xs, ys=res.ys, err_m=res.err_m)
    qc = render_qc(read_frame(vpath, pts.t, meta.fps), res, pts, cc, f"calib  video_hash={vh}")
    qd = Path(qc_dir)
    qd.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(qd / f"{vid}_calib.png"), qc)
    stage.commit(extra={"video_id": vid})
    log.info("calib: rms %.2f px, loo %.2f px, err side0 %.2f m / side1 %.2f m, low_precision %s",
             res.rms_px, res.loo_rms_px, res.err_m_side0, res.err_m_side1, res.low_precision)
    return res


def load_result(cfg: dict[str, Any], vhash: str) -> tuple[Result, dict[str, Any]]:
    dirs = cache.find_completed(cache.work_root(cfg), vhash, STAGE)
    if not dirs:
        raise CalibError(f"calib が未実行です(video_hash={vhash})")
    d = json.loads((dirs[0] / RESULT_NAME).read_text(encoding="utf-8"))
    z = np.load(dirs[0] / ERRMAP_NAME)
    c = d["calib"]
    pts = d["points"]
    res = Result(np.array(d["H_court"]).reshape(3, 3), [p["name"] for p in pts],
                 np.array([p["check"] for p in pts]), np.array([p["reproj_px"] for p in pts]),
                 np.array([np.nan if p["loo_px"] is None else p["loo_px"] for p in pts]),
                 c["rms_px"], c["loo_rms_px"], d["cond"], c["sigma_px"], z["xs"], z["ys"], z["err_m"],
                 c["err_m_side0"], c["err_m_side1"], c["low_precision"])
    return res, d
