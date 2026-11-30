"""roster.yaml の読込・検証(SPEC 3.7)。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .sidecar import TEAM_SLOTS, TEAMS


class RosterError(ValueError):
    pass


@dataclass
class Seed:
    t: float
    points: dict[int, tuple[float, float]]  # slot -> 画像上の (u, v)


@dataclass
class Swap:
    t: float
    slots: tuple[int, int]


@dataclass
class Roster:
    focus_team: str
    players: list[dict[str, Any]]  # {slot, team, name}
    seeds: list[Seed]
    swaps: list[Swap] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.players)

    def name(self, slot: int) -> str:
        return next(p["name"] for p in self.players if p["slot"] == slot)

    def team(self, slot: int) -> str:
        return next(p["team"] for p in self.players if p["slot"] == slot)

    def meta(self) -> list[dict[str, Any]]:
        return [{"slot": p["slot"], "team": p["team"], "name": p["name"]} for p in self.players]


def parse(d: Any) -> Roster:
    if not isinstance(d, dict):
        raise RosterError("roster: トップレベルが dict ではありません")
    ft = d.get("focus_team")
    if ft not in TEAMS:
        raise RosterError(f"focus_team: A|B であること(実際 {ft!r})")
    ps = d.get("players")
    if not isinstance(ps, list) or len(ps) not in (2, 4):
        raise RosterError("players: 2 人または 4 人の list であること")
    slots = []
    for i, p in enumerate(ps):
        if not isinstance(p, dict):
            raise RosterError(f"players[{i}]: dict であること")
        s, t, n = p.get("slot"), p.get("team"), p.get("name")
        if not isinstance(s, int) or isinstance(s, bool) or not 0 <= s <= 3:
            raise RosterError(f"players[{i}].slot: 0–3 の整数であること")
        if t not in TEAMS or s not in TEAM_SLOTS[t]:
            raise RosterError(f"players[{i}]: slot {s} は team {t!r} に属さない(A={{0,1}}, B={{2,3}})")
        if not isinstance(n, str) or not n:
            raise RosterError(f"players[{i}].name: 空でない文字列であること")
        slots.append(s)
    if len(set(slots)) != len(slots):
        raise RosterError("players: slot が重複しています")
    seeds = []
    for i, sd in enumerate(d.get("seeds") or []):
        t = sd.get("t") if isinstance(sd, dict) else None
        pts = sd.get("points") if isinstance(sd, dict) else None
        if not isinstance(t, (int, float)) or not isinstance(pts, dict):
            raise RosterError(f"seeds[{i}]: {{t, points}} であること")
        pp = {}
        for k, uv in pts.items():
            k = int(k)
            if k not in slots:
                raise RosterError(f"seeds[{i}].points: 未知のスロット {k}")
            if not (isinstance(uv, (list, tuple)) and len(uv) == 2):
                raise RosterError(f"seeds[{i}].points[{k}]: [u, v] であること")
            pp[k] = (float(uv[0]), float(uv[1]))
        if set(pp) != set(slots):
            raise RosterError(f"seeds[{i}]: 全スロット {sorted(slots)} の点が必要です")
        seeds.append(Seed(float(t), pp))
    if not seeds:
        raise RosterError("seeds: 1 件以上必要です")
    seeds.sort(key=lambda s: s.t)
    swaps = []
    for i, sw in enumerate(d.get("swaps") or []):
        sl = sw.get("slots") if isinstance(sw, dict) else None
        if not (isinstance(sl, list) and len(sl) == 2 and all(s in slots for s in sl) and sl[0] != sl[1]):
            raise RosterError(f"swaps[{i}].slots: 異なる 2 スロットであること")
        swaps.append(Swap(float(sw["t"]), (int(sl[0]), int(sl[1]))))
    swaps.sort(key=lambda s: s.t)
    return Roster(ft, sorted(ps, key=lambda p: p["slot"]), seeds, swaps)


def load(path: str | Path) -> Roster:
    p = Path(path)
    if not p.is_file():
        raise RosterError(f"roster.yaml がありません: {p}")
    return parse(yaml.safe_load(p.read_text(encoding="utf-8")))
