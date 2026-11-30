"""sidecar スキーマ v0.3 の定義・入出力・validate(SPEC 3.1)。

全出力は validate を通してから書き出す。JSON 書き出しは allow_nan=False とし、
NaN を含む配列が不正な JSON として出ることを防ぐ(NaN の JSON 表現は TODO.md Q1 で未決)。
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

SCHEMA = "0.3"

STROKES = ("sv_s", "sv_l", "clear", "drop", "smash", "net", "lift",
           "drive", "push", "block", "unknown")
OUTCOMES = ("WIN", "OUT", "NET", "")
TO_SRC = ("next_hitter", "manual")
TEAMS = ("A", "B")
TEAM_SLOTS = {"A": (0, 1), "B": (2, 3)}  # SPEC 3.5
N_SLOTS = 4

_HASH_RE = re.compile(r"^[0-9a-f]{12}$")


class SidecarError(ValueError):
    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("sidecar validate 失敗:\n  " + "\n  ".join(problems))


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _finite(v: Any) -> bool:
    return _is_num(v) and math.isfinite(v)


def _xy(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 2 and all(_finite(a) for a in v)


class _V:
    def __init__(self) -> None:
        self.p: list[str] = []

    def err(self, msg: str) -> None:
        self.p.append(msg)

    def need(self, cond: bool, msg: str) -> bool:
        if not cond:
            self.err(msg)
        return cond


def _check_meta(v: _V, m: Any) -> dict[str, Any]:
    if not v.need(isinstance(m, dict), "meta: dict ではありません"):
        return {}
    v.need(m.get("schema") == SCHEMA, f"meta.schema: {SCHEMA!r} であること(実際 {m.get('schema')!r})")
    v.need(_finite(m.get("fps")) and m.get("fps", 0) > 0, "meta.fps: 正の数であること")
    v.need(_finite(m.get("dur")) and m.get("dur", -1) >= 0, "meta.dur: 0 以上の数であること")
    vh = m.get("video_hash")
    v.need(isinstance(vh, str) and bool(_HASH_RE.match(vh)), "meta.video_hash: 16 進 12 桁であること")
    if "H_court" in m:
        H = m["H_court"]
        if v.need(isinstance(H, list) and len(H) == 9 and all(_finite(a) for a in H),
                  "meta.H_court: 有限数 9 要素であること"):
            v.need(abs(H[8] - 1.0) < 1e-9, "meta.H_court: h33=1 に正規化されていること")
    n = m.get("n_players", 2)
    v.need(n in (2, 4), "meta.n_players: 2 または 4 であること")
    if "roster" in m or n == 4:
        r = m.get("roster")
        if v.need(isinstance(r, list) and len(r) == n,
                  f"meta.roster: n_players={n} 件の list であること"):
            slots = []
            for i, e in enumerate(r):
                if not v.need(isinstance(e, dict), f"meta.roster[{i}]: dict であること"):
                    continue
                s, t = e.get("slot"), e.get("team")
                ok = v.need(_is_int(s) and 0 <= s < N_SLOTS, f"meta.roster[{i}].slot: 0–3 の整数であること")
                v.need(t in TEAMS, f"meta.roster[{i}].team: A|B であること")
                v.need(isinstance(e.get("name"), str) and e.get("name") != "",
                       f"meta.roster[{i}].name: 空でない文字列であること")
                if ok and t in TEAMS:
                    v.need(s in TEAM_SLOTS[t], f"meta.roster[{i}]: slot {s} は team {t} に属さない")
                if ok:
                    slots.append(s)
            v.need(len(slots) == len(set(slots)), "meta.roster: slot が重複しています")
    if "focus_team" in m:
        v.need(m["focus_team"] in TEAMS, "meta.focus_team: A|B であること")
    if "calib" in m:
        c = m["calib"]
        if v.need(isinstance(c, dict), "meta.calib: dict であること"):
            v.need(_is_int(c.get("n_pts")) and c.get("n_pts", 0) >= 4, "meta.calib.n_pts: 4 以上の整数")
            for k in ("rms_px", "loo_rms_px", "sigma_px", "err_m_side0", "err_m_side1"):
                v.need(_finite(c.get(k)) and c.get(k, -1) >= 0, f"meta.calib.{k}: 0 以上の有限数")
            lp = c.get("low_precision")
            v.need(isinstance(lp, list) and all(a in (0, 1) for a in lp) and len(set(lp)) == len(lp),
                   "meta.calib.low_precision: 0|1 の重複なし list")
    return m


def _check_hit(v: _V, i: int, e: dict[str, Any], n: int) -> None:
    at = f"events[{i}](hit)"
    if "p" in e:
        v.need(e["p"] in (0, 1) and _is_int(e["p"]), f"{at}.p: 0|1")
    if "h" in e:
        v.need(_is_int(e["h"]) and 0 <= e["h"] < n, f"{at}.h: 0–{n - 1} の整数")
    if "s" in e:
        v.need(e["s"] in STROKES, f"{at}.s: 球種キー {STROKES} のいずれか")
    for k in ("from", "to"):
        if k in e:
            v.need(_xy(e[k]), f"{at}.{k}: 有限数 2 要素")
    if "to_src" in e:
        v.need(e["to_src"] in TO_SRC, f"{at}.to_src: {TO_SRC} のいずれか")
        v.need("to" in e, f"{at}: to_src があるのに to がありません")
    if "pos" in e:
        pos = e["pos"]
        v.need(isinstance(pos, list) and len(pos) == 2 * n
               and all(a is None or _finite(a) for a in pos),
               f"{at}.pos: 有限数または null の {2 * n} 要素")
    if "f" in e:
        v.need(_finite(e["f"]) and e["f"] >= 0, f"{at}.f: 0 以上")


def _check_end(v: _V, i: int, e: dict[str, Any]) -> None:
    at = f"events[{i}](end)"
    v.need(_is_int(e.get("rally")) and e.get("rally", -1) >= 0, f"{at}.rally: 0 以上の整数")
    v.need(e.get("winner", None) in (0, 1, None) and not isinstance(e.get("winner"), bool),
           f"{at}.winner: 0|1|null")
    v.need(e.get("outcome") in OUTCOMES, f"{at}.outcome: {OUTCOMES} のいずれか")
    v.need(_is_int(e.get("shots")) and e.get("shots", -1) >= 0, f"{at}.shots: 0 以上の整数")


def _check_flag(v: _V, i: int, e: dict[str, Any], n: int) -> None:
    at = f"events[{i}](flag)"
    v.need(isinstance(e.get("rule"), str) and e.get("rule") != "", f"{at}.rule: 空でない文字列")
    v.need(e.get("team") in TEAMS, f"{at}.team: A|B")
    sl = e.get("slots")
    v.need(isinstance(sl, list) and len(sl) > 0 and all(_is_int(s) and 0 <= s < n for s in sl),
           f"{at}.slots: 0–{n - 1} の整数の list")
    for k in ("rally", "shot"):
        v.need(_is_int(e.get(k)) and e.get(k, -1) >= 0, f"{at}.{k}: 0 以上の整数")
    c = e.get("clip")
    v.need(isinstance(c, list) and len(c) == 2 and all(_finite(a) for a in c) and c[0] <= c[1],
           f"{at}.clip: [t0, t1](t0 ≤ t1)")
    v.need(isinstance(e.get("metrics"), dict) and len(e.get("metrics", {})) > 0,
           f"{at}.metrics: 空でない dict")
    v.need(isinstance(e.get("msg"), str) and e.get("msg") != "", f"{at}.msg: 空でない文字列")


def _check_events(v: _V, evs: Any, meta: dict[str, Any]) -> None:
    if not v.need(isinstance(evs, list), "events: list ではありません"):
        return
    n = meta.get("n_players", 2) if meta.get("n_players") in (2, 4) else 2
    dur = meta.get("dur") if _finite(meta.get("dur")) else math.inf
    last_t = -math.inf
    for i, e in enumerate(evs):
        if not v.need(isinstance(e, dict), f"events[{i}]: dict ではありません"):
            continue
        t = e.get("t")
        if not v.need(_finite(t) and 0 <= t <= dur + 1e-6, f"events[{i}].t: 0 ≤ t ≤ dur の有限数"):
            continue
        typ = e.get("type")
        if typ is None:
            _check_hit(v, i, e, n)
        elif typ == "end":
            _check_end(v, i, e)
        elif typ == "flag":
            _check_flag(v, i, e, n)
            continue  # flag は単調性の対象外
        else:
            v.err(f"events[{i}].type: 未知の値 {typ!r}")
            continue
        v.need(t >= last_t, f"events[{i}].t: hit/end の t が単調増加していません({last_t} → {t})")
        last_t = t


def _arr(v: _V, tr: dict[str, Any], key: str, length: int, *, nan_ok: bool,
         lo: float | None = None, hi: float | None = None) -> None:
    a = tr[key]
    if not v.need(isinstance(a, list), f"tracks.{key}: list であること"):
        return
    if not v.need(len(a) == length, f"tracks.{key}: 長さ {length} であること(実際 {len(a)})"):
        return
    for j, x in enumerate(a):
        if not _is_num(x):
            v.err(f"tracks.{key}[{j}]: 数値ではありません")
            return
        if math.isnan(x):
            if not nan_ok:
                v.err(f"tracks.{key}[{j}]: NaN は players_d 以外では不可")
                return
            continue
        if not math.isfinite(x) or (lo is not None and x < lo) or (hi is not None and x > hi):
            v.err(f"tracks.{key}[{j}]: 範囲外 {x}")
            return


def _check_tracks(v: _V, tr: Any, meta: dict[str, Any]) -> None:
    if not v.need(isinstance(tr, dict), "tracks: dict ではありません"):
        return
    F = tr.get("F")
    if not v.need(_is_int(F) and F >= 0, "tracks.F: 0 以上の整数"):
        return
    n = meta.get("n_players", 2)
    if "players" in tr:
        v.need(n == 2, "tracks.players: n_players=2 のときのみ")
        _arr(v, tr, "players", F * 4, nan_ok=False)
    if "players_d" in tr:
        v.need(n == 4, "tracks.players_d: n_players=4 のときのみ")
        _arr(v, tr, "players_d", F * 8, nan_ok=True)
    if "players_conf" in tr:
        _arr(v, tr, "players_conf", F * 4, nan_ok=False, lo=0.0, hi=1.0)
    if "players_err" in tr:
        _arr(v, tr, "players_err", F * 4, nan_ok=False, lo=0.0)
    if "shuttle" in tr:
        s = tr["shuttle"]
        if v.need(isinstance(s, list) and len(s) in (F * 3, F * 4),
                  f"tracks.shuttle: 長さ {F * 3} または {F * 4} であること"):
            _arr(v, tr, "shuttle", len(s), nan_ok=False)
    if "shuttle_px" in tr:
        _arr(v, tr, "shuttle_px", F * 3, nan_ok=False)


def validate(obj: Any) -> None:
    """不正なら全問題点を列挙した SidecarError を送出する。"""
    v = _V()
    if not isinstance(obj, dict):
        raise SidecarError(["トップレベルが dict ではありません"])
    for k in ("meta", "events", "tracks"):
        v.need(k in obj, f"{k}: 必須キーがありません")
    meta = _check_meta(v, obj.get("meta"))
    if "events" in obj:
        _check_events(v, obj["events"], meta)
    if "tracks" in obj:
        _check_tracks(v, obj["tracks"], meta)
    if v.p:
        raise SidecarError(v.p)


def write(path: str | Path, obj: dict[str, Any]) -> Path:
    validate(obj)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(txt, encoding="utf-8")
    tmp.replace(p)
    return p


def read(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
