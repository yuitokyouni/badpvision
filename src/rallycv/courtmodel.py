"""コート寸法と名前付き交点の辞書(SPEC 3.5)。

座標はメートル。原点 = 手前サイドから見て左のコーナー。
x ∈ [0, WIDTH](幅)、y ∈ [0, LENGTH](長さ)、ネットは y = NET_Y。
v1 ではライン中心線で近似する(ライン幅 40 mm は無視)。
"""

from __future__ import annotations

WIDTH = 6.10
LENGTH = 13.40
NET_Y = 6.70

# 縦線(x 一定): ダブルスサイドライン、シングルスサイドライン、センターライン
XS = (0.0, 0.46, 3.05, 5.64, 6.10)
# 横線(y 一定): バックバウンダリー、ダブルスロングサービスライン、ショートサービスライン(両サイド)
YS = (0.0, 0.76, 4.72, 8.68, 12.64, 13.40)

CENTER_X = 3.05
# センターラインが存在する y 区間(ショートサービスラインからバックバウンダリーまで)
CENTER_Y_RANGES = ((0.0, 4.72), (8.68, 13.40))

POSTS = {"post_L": (0.0, NET_Y), "post_R": (WIDTH, NET_Y)}


def _fmt(v: float) -> str:
    # 例: 0 -> "0", 0.46 -> "0.46", 6.10 -> "6.1"(SPEC の例 "x0_y0" に合わせ、末尾 0 を落とす)
    return f"{v:g}"


def point_name(x: float, y: float) -> str:
    return f"x{_fmt(x)}_y{_fmt(y)}"


def _exists(x: float, y: float) -> bool:
    if x != CENTER_X:
        return True
    return any(lo <= y <= hi for lo, hi in CENTER_Y_RANGES)


def _build() -> dict[str, tuple[float, float]]:
    pts: dict[str, tuple[float, float]] = {}
    for y in YS:
        for x in XS:
            if _exists(x, y):
                pts[point_name(x, y)] = (x, y)
    pts.update(POSTS)
    return pts


INTERSECTIONS: dict[str, tuple[float, float]] = _build()


def side_of(y: float) -> int:
    """サイド 0 = y < NET_Y(手前)、1 = それ以外。"""
    return 0 if y < NET_Y else 1


def lines() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """描画用のライン線分(コート座標)。ネットも含む。"""
    segs = []
    for y in YS:
        segs.append(((0.0, y), (WIDTH, y)))
    for x in XS:
        if x == CENTER_X:
            for lo, hi in CENTER_Y_RANGES:
                segs.append(((x, lo), (x, hi)))
        else:
            segs.append(((x, 0.0), (x, LENGTH)))
    segs.append(((0.0, NET_Y), (WIDTH, NET_Y)))
    return segs
