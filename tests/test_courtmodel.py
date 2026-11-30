from rallycv import courtmodel as cm


def test_intersection_count():
    # 縦線 5 本 × 横線 6 本。センターラインは全 6 本の横線 y で存在区間内にあるため除外は 0、
    # これにネットポスト根元 2 点を加えて 32 点。
    assert len(cm.INTERSECTIONS) == 32
    assert len(cm.INTERSECTIONS) == len(set(cm.INTERSECTIONS.values()))


def test_names_and_coords():
    assert cm.INTERSECTIONS["x0_y0"] == (0.0, 0.0)
    assert cm.INTERSECTIONS["x0.46_y0.76"] == (0.46, 0.76)
    assert cm.INTERSECTIONS["x6.1_y13.4"] == (6.10, 13.40)
    assert cm.INTERSECTIONS["x3.05_y4.72"] == (3.05, 4.72)
    assert cm.INTERSECTIONS["x3.05_y8.68"] == (3.05, 8.68)
    assert cm.INTERSECTIONS["post_L"] == (0.0, 6.70)
    assert cm.INTERSECTIONS["post_R"] == (6.10, 6.70)


def test_nonexistent_excluded():
    # ネット上(y=6.70)にはセンターラインもサイドラインとの交点も無い(ポストのみ)
    for x in cm.XS:
        assert cm.point_name(x, cm.NET_Y) not in cm.INTERSECTIONS
    # センターラインはネット側の区間 (4.72, 8.68) に存在しない
    assert not cm._exists(3.05, 6.0)
    assert not cm._exists(3.05, 5.0)
    assert cm._exists(3.05, 4.72) and cm._exists(3.05, 8.68)
    # 6.10 を "6.10" と書いた名前は辞書に無い(名前は末尾 0 を落とす)
    assert "x6.10_y0" not in cm.INTERSECTIONS


def test_center_line_absent_between_service_lines():
    segs = [s for s in cm.lines() if s[0][0] == s[1][0] == cm.CENTER_X]
    assert segs == [((3.05, 0.0), (3.05, 4.72)), ((3.05, 8.68), (3.05, 13.40))]


def test_side_of():
    assert cm.side_of(0.0) == 0
    assert cm.side_of(6.69) == 0
    assert cm.side_of(6.70) == 1
    assert cm.side_of(13.4) == 1
