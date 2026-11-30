"""calib の単体テスト。既知の H から作った点で、推定・LOO・精度マップ・検査を確かめる。"""

import json

import numpy as np
import pytest

from rallycv import cache, calib, courtmodel as cm

CFG = cache.load_config()["calib"]

# 高い位置の後方カメラを模した H(コート m → 1920x1080 px)
H_TRUE = np.array([[150.0, 0.0, 500.0], [0.0, -40.0, 1000.0], [0.0, 0.08, 1.0]])  # 奥ほど小さく写る


def _same_h(H, tol_px=1e-3):
    grid = np.array([(x, y) for x in np.linspace(0, cm.WIDTH, 7) for y in np.linspace(0, cm.LENGTH, 9)])
    return np.abs(calib.project(H, grid) - calib.project(H_TRUE, grid)).max() < tol_px


def _pts(names, noise=0.0, check=(), seed=0):
    rng = np.random.default_rng(seed)
    court = np.array([cm.INTERSECTIONS[n] for n in names])
    img = calib.project(H_TRUE, court) + rng.normal(0, noise, (len(names), 2))
    return calib.Points(list(names), court, img, np.array([n in check for n in names]))


GOOD = ["x0_y0", "x6.1_y0", "x0_y4.72", "x6.1_y4.72", "x0_y8.68", "x6.1_y8.68",
        "x0_y13.4", "x6.1_y13.4", "x3.05_y0.76"]


def test_exact_recovery():
    r = calib.calibrate(_pts(GOOD), CFG)
    assert _same_h(r.H)
    assert r.rms_px < 1e-4 and r.loo_rms_px < 1e-4
    assert r.problems == []


def test_error_grows_with_depth():
    r = calib.calibrate(_pts(GOOD), CFG)
    assert r.err_m_side1 > r.err_m_side0
    near, far = calib.error_m(r.H, [(3.05, 1.0), (3.05, 12.0)], 4.0)
    assert far > near


def test_error_m_matches_finite_difference():
    # 画素を sigma だけ動かしたときのコート上の変位の最大値と、ヤコビアンからの値が一致する
    xy = np.array([[2.0, 9.0]])
    uv = calib.project(H_TRUE, xy)[0]
    disp = []
    for a in np.linspace(0, np.pi, 181):
        d = 1e-3 * np.array([np.cos(a), np.sin(a)])
        disp.append(np.linalg.norm(calib.unproject(H_TRUE, [uv + d])[0] - xy[0]) / 1e-3)
    assert calib.error_m(H_TRUE, xy, 1.0)[0] == pytest.approx(max(disp), rel=1e-3)


def test_one_sided_points_rejected():
    near = ["x0_y0", "x6.1_y0", "x0.46_y0.76", "x5.64_y0.76", "x0_y4.72", "x6.1_y4.72", "post_L", "post_R"]
    with pytest.raises(calib.CalibError, match="奥ハーフ"):
        calib.calibrate(_pts(near), CFG)
    r = calib.calibrate(_pts(near), CFG, enforce=False)
    assert any("奥ハーフ" in p for p in r.problems)


def test_posts_count_for_neither_side():
    pts = _pts(["x0_y0", "x6.1_y0", "post_L", "post_R", "x0_y13.4", "x6.1_y13.4"])
    assert calib.check_layout(pts, 6) == []
    pts = _pts(["x0_y0", "post_L", "post_R", "x0_y12.64", "x0_y13.4", "x6.1_y13.4"])
    assert any("手前" in p for p in calib.check_layout(pts, 6))


def test_check_points_not_used_for_fit():
    pts = _pts(GOOD + ["x0.46_y12.64", "x5.64_y0.76"], check=("x0.46_y12.64", "x5.64_y0.76"))
    pts.image[-1] += 30.0  # check 点を大きくずらしても H は変わらない
    r = calib.calibrate(pts, CFG)
    assert _same_h(r.H)
    assert r.reproj_px[-1] == pytest.approx(30.0 * np.sqrt(2), rel=1e-3)
    assert np.isnan(r.loo_px[-1]) and r.fit_count == len(GOOD)


def test_outlier_reported_by_loo():
    pts = _pts(GOOD, noise=0.3)
    pts.image[3] += [25.0, -10.0]
    with pytest.raises(calib.CalibError, match="x6.1_y4.72"):
        calib.calibrate(pts, CFG)


def test_collinear_rejected():
    names = ["x0_y0", "x0_y0.76", "x0_y4.72", "x0_y8.68", "x0_y12.64", "x0_y13.4", "x6.1_y0", "x6.1_y13.4"]
    pts = _pts(names)
    pts.check[:] = False
    # 1 本の直線上の 6 点だけ → 退化
    pts6 = calib.Points(names[:6], pts.court[:6], pts.image[:6], np.zeros(6, bool))
    with pytest.raises(calib.CalibError):
        calib.calibrate(pts6, {**CFG, "min_pts": 4})


def test_load_points(tmp_path):
    p = tmp_path / "v.calib.json"
    p.write_text(json.dumps({"video_hash": "a1b2c3d4e5f6", "t": 3.0, "points": [
        {"name": "x0_y0", "u": 1.0, "v": 2.0}, {"name": "post_R", "u": 3.0, "v": 4.0, "check": True}]}))
    pts = calib.load_points(p)
    assert pts.names == ["x0_y0", "post_R"] and pts.check.tolist() == [False, True]
    p.write_text(json.dumps({"points": [{"name": "x3.05_y6.7", "u": 1, "v": 2}]}))
    with pytest.raises(calib.CalibError, match="未知"):
        calib.load_points(p)


def test_render_qc_runs():
    pts = _pts(GOOD, noise=0.5, seed=1)
    r = calib.calibrate(pts, CFG)
    out = calib.render_qc(np.zeros((1080, 1920, 3), np.uint8), r, pts, CFG, "test")
    assert out.shape[0] == 1080 and out.shape[1] > 1920
