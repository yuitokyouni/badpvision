"""追跡ロジックの単体テスト(検出は合成。実動画での確認は M8 の完了条件で別途行う)。"""

import numpy as np

from rallycv import cache, calib, players, roster

CP = cache.load_config()["players"]
H = np.array([[150.0, 0.0, 500.0], [0.0, -40.0, 1000.0], [0.0, 0.08, 1.0]])


def _hist(i):
    h = np.zeros(int(np.prod(players.HIST_BINS)), np.float32)
    h[i * 10:(i * 10) + 5] = 0.2
    return h


def _dets(paths_xy, frames, swap_order=False):
    """paths_xy: (n, T, 2) コート座標の真の軌跡 → bbox・足首付きの合成検出。"""
    rec = {k: [] for k in ("frame", "box", "score", "kps", "hist")}
    n = len(paths_xy)
    for t, f in enumerate(frames):
        order = range(n)[::-1] if swap_order else range(n)
        for j in order:
            u, v = calib.project(H, paths_xy[j][t:t + 1])[0]
            kps = np.zeros((17, 3), np.float32)
            r = CP["sole_ratio"]
            kps[15] = (u - 5, v - r * 100, 0.9)   # 足首 → 靴底は ratio × すね長(100 px)下
            kps[16] = (u + 5, v - r * 100, 0.9)
            kps[13] = (u - 5, v - r * 100 - 100, 0.9)
            kps[14] = (u + 5, v - r * 100 - 100, 0.9)
            rec["frame"].append(f)
            rec["box"].append([u - 20, v - 100, u + 20, v + 2])
            rec["score"].append(0.95)
            rec["kps"].append(kps)
            rec["hist"].append(_hist(j))
    return players.Dets(np.array(frames), np.array(rec["frame"]), np.array(rec["box"], np.float32),
                        np.array(rec["score"], np.float32), np.array(rec["kps"]), np.array(rec["hist"]))


def _roster(seed_px, t=0.0):
    return roster.parse({
        "focus_team": "A",
        "players": [{"slot": 0, "team": "A", "name": "a"}, {"slot": 1, "team": "A", "name": "b"},
                    {"slot": 2, "team": "B", "name": "c"}, {"slot": 3, "team": "B", "name": "d"}],
        "seeds": [{"t": t, "points": {i: list(p) for i, p in enumerate(seed_px)}}]})


def _paths(T=40):
    s = np.linspace(0, 1, T)[:, None]
    return np.stack([
        np.c_[1.5 + 3.0 * s[:, 0], 2.0 + 0 * s[:, 0]],      # 0: 横に移動
        np.c_[4.5 - 3.0 * s[:, 0], 2.6 + 0 * s[:, 0]],      # 1: 0 とすれ違う
        np.c_[1.5 + 0 * s[:, 0], 10.0 + 1.0 * s[:, 0]],
        np.c_[4.5 + 0 * s[:, 0], 11.0 - 1.0 * s[:, 0]],
    ])


def test_sole_points_rules():
    k = np.zeros((17, 3))
    r = 0.25
    assert np.isnan(players.sole_points(k, 0.3, r)).all()            # 足首が無い
    k[15] = (10, 100, 0.9)
    assert np.isnan(players.sole_points(k, 0.3, r)).all()            # 膝が無ければすね長が分からない
    k[13] = (10, 60, 0.9)                                            # すね長 40
    sp = players.sole_points(k, 0.3, r)
    assert np.allclose(sp[0], [10, 110]) and np.isnan(sp[1]).all()
    k[16] = (30, 90, 0.9)                                            # 右膝が無い → 左のすね長を使う
    assert np.allclose(players.sole_points(k, 0.3, r)[1], [30, 100])
    k[14] = (30, 10, 0.9)                                            # 右のすね長 80
    assert np.allclose(players.sole_points(k, 0.3, r)[1], [30, 110])


def test_position_is_mean_of_two_soles_in_court():
    k = np.zeros((1, 17, 3), np.float32)
    r = CP["sole_ratio"]
    soles_xy = np.array([[2.0, 3.0], [2.6, 3.4]])
    soles_px = calib.project(H, soles_xy)
    for i, (a, kn) in enumerate(((15, 13), (16, 14))):
        k[0, a] = (*(soles_px[i] - [0, r * 80]), 0.9)
        k[0, kn] = (*(soles_px[i] - [0, r * 80 + 80]), 0.9)
    d = players.Dets(np.array([0]), np.array([0]), np.array([[0, 0, 1, 1]], np.float32),
                     np.array([0.99], np.float32), k, np.zeros((1, 128), np.float32))
    px, feet, xy = players.feet_of(d, H, CP)
    assert np.allclose(feet[0], soles_xy, atol=1e-4)
    assert np.allclose(xy[0], soles_xy.mean(0), atol=1e-4)


def test_gate_excludes_outside_court():
    xy = np.array([[3.0, 6.0], [-1.5, 6.0], [3.0, -3.0], [3.0, 15.5], [7.0, 1.0]])
    assert players.in_gate(xy, CP).tolist() == [True, False, False, True, True]


def test_track_follows_crossing_players():
    P = _paths()
    frames = list(range(0, 80, 2))
    d = _dets(P, frames, swap_order=True)  # 検出の並び順は毎フレーム逆(順序に依存しないこと)
    seed_px = calib.project(H, P[:, 0])
    seed_px[:, 1] -= 40  # シード点は胴体あたりをクリックする想定
    tr = players.track(d, H, _roster(seed_px), CP, fps=30)
    assert tr.det.min() >= 0
    assert np.nanmax(np.abs(tr.xy - np.transpose(P, (1, 0, 2)))) < 1e-6


def test_swap_correction():
    P = _paths()
    frames = list(range(0, 80, 2))
    d = _dets(P, frames)
    r = _roster(calib.project(H, P[:, 0]))
    r.swaps.append(roster.Swap(1.0, (0, 1)))
    tr = players.track(d, H, r, CP, fps=30)
    late = tr.frames >= 30
    assert np.allclose(tr.xy[late, 0], P[1][late])
    assert np.allclose(tr.xy[~late, 0], P[0][~late])


def test_expand_interpolates_short_gaps_only():
    fr = np.array([0, 2, 4, 30, 32])
    xy = np.full((5, 1, 2), np.nan)
    xy[:, 0] = [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]]
    nan4 = np.full((5, 1, 2, 2), np.nan)
    tr = players.Track(fr, np.zeros((5, 1), int), xy, nan4, nan4.copy(), np.full((5, 1), 0.9), np.zeros((5, 1), bool))
    raw, sm, conf = players.expand(tr, 40, 30, {**CP, "smooth_win": 3})
    assert raw[1, 0, 0] == 0.5 and conf[1, 0] > 0
    assert np.isnan(raw[10, 0, 0]) and conf[10, 0] == 0          # 4 → 30 は 26 フレーム > 0.5 s
    assert np.isnan(raw[35, 0, 0])                               # 観測範囲外
