"""Sidecar schema v0.2 — constants, I/O, and validation (SPEC 3.1)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "0.2"

STROKE_KEYS = frozenset(
    {
        "sv_s",
        "sv_l",
        "clear",
        "drop",
        "smash",
        "net",
        "lift",
        "drive",
        "push",
        "block",
        "unknown",
    }
)

OUTCOMES = frozenset({"WIN", "OUT", "NET", ""})

COURT_X_MAX = 6.10
COURT_Y_MAX = 13.40
NET_Y = 6.70


class SidecarValidationError(ValueError):
    """Raised when a sidecar object fails schema validation."""


def load(path: Path | str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    validate(obj)
    return obj


def dump(obj: dict[str, Any], path: Path | str) -> None:
    validate(obj)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def validate(obj: Any) -> None:
    """Validate sidecar schema v0.2. Raises SidecarValidationError on failure."""
    if not isinstance(obj, dict):
        raise SidecarValidationError("sidecar must be an object")

    meta = obj.get("meta")
    if not isinstance(meta, dict):
        raise SidecarValidationError("meta must be an object")
    _validate_meta(meta)

    events = obj.get("events")
    if not isinstance(events, list):
        raise SidecarValidationError("events must be an array")
    _validate_events(events)

    tracks = obj.get("tracks")
    if not isinstance(tracks, dict):
        raise SidecarValidationError("tracks must be an object")
    _validate_tracks(tracks)


def _require_number(d: dict[str, Any], key: str, *, positive: bool = False, nonneg: bool = False) -> float:
    if key not in d:
        raise SidecarValidationError(f"missing required field: {key}")
    v = d[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise SidecarValidationError(f"{key} must be a number")
    if not math.isfinite(float(v)):
        raise SidecarValidationError(f"{key} must be finite")
    if positive and float(v) <= 0:
        raise SidecarValidationError(f"{key} must be > 0")
    if nonneg and float(v) < 0:
        raise SidecarValidationError(f"{key} must be >= 0")
    return float(v)


def _validate_meta(meta: dict[str, Any]) -> None:
    schema = meta.get("schema")
    if schema != SCHEMA_VERSION:
        raise SidecarValidationError(f"meta.schema must be {SCHEMA_VERSION!r}, got {schema!r}")

    fps = _require_number(meta, "fps", positive=True)
    if fps not in (30.0, 60.0) and fps != int(fps):
        # Allow exact 30/60 and other positive fps (CFR); warn-level not needed.
        pass
    _require_number(meta, "dur", nonneg=True)

    vh = meta.get("video_hash")
    if not isinstance(vh, str) or not vh:
        raise SidecarValidationError("meta.video_hash must be a non-empty string")

    if "H_court" in meta and meta["H_court"] is not None:
        h = meta["H_court"]
        if not isinstance(h, list) or len(h) != 9:
            raise SidecarValidationError("meta.H_court must be 9 numbers (row-major 3x3)")
        for i, x in enumerate(h):
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
                raise SidecarValidationError(f"meta.H_court[{i}] must be a finite number")


def _is_hit_event(ev: dict[str, Any]) -> bool:
    return ev.get("type") != "end"


def _validate_events(events: list[Any]) -> None:
    prev_t: float | None = None
    for i, ev in enumerate(events):
        if not isinstance(ev, dict):
            raise SidecarValidationError(f"events[{i}] must be an object")
        t = _require_number(ev, "t", nonneg=True)
        if prev_t is not None and t < prev_t:
            raise SidecarValidationError(
                f"events[{i}].t must be non-decreasing (got {t} < {prev_t})"
            )
        prev_t = t

        if ev.get("type") == "end":
            _validate_end_event(ev, i)
        else:
            _validate_hit_event(ev, i)


def _validate_hit_event(ev: dict[str, Any], i: int) -> None:
    if "p" in ev and ev["p"] is not None:
        p = ev["p"]
        if p not in (0, 1):
            raise SidecarValidationError(f"events[{i}].p must be 0 or 1")
    if "s" in ev and ev["s"] is not None:
        s = ev["s"]
        if not isinstance(s, str) or s not in STROKE_KEYS:
            raise SidecarValidationError(
                f"events[{i}].s must be one of {sorted(STROKE_KEYS)}, got {s!r}"
            )
    for key in ("from", "to"):
        if key in ev and ev[key] is not None:
            _validate_court_xy(ev[key], f"events[{i}].{key}")
    if "f" in ev and ev["f"] is not None:
        f = ev["f"]
        if isinstance(f, bool) or not isinstance(f, (int, float)) or not math.isfinite(float(f)) or float(f) < 0:
            raise SidecarValidationError(f"events[{i}].f must be a non-negative finite number")


def _validate_end_event(ev: dict[str, Any], i: int) -> None:
    if ev.get("type") != "end":
        raise SidecarValidationError(f"events[{i}].type must be 'end'")
    if "rally" not in ev:
        raise SidecarValidationError(f"events[{i}].rally is required for end events")
    rally = ev["rally"]
    if isinstance(rally, bool) or not isinstance(rally, int) or rally < 0:
        raise SidecarValidationError(f"events[{i}].rally must be a non-negative int")

    if "winner" not in ev:
        raise SidecarValidationError(f"events[{i}].winner is required for end events")
    w = ev["winner"]
    if w is not None and w not in (0, 1):
        raise SidecarValidationError(f"events[{i}].winner must be 0, 1, or null")

    if "outcome" not in ev:
        raise SidecarValidationError(f"events[{i}].outcome is required for end events")
    outcome = ev["outcome"]
    if not isinstance(outcome, str) or outcome not in OUTCOMES:
        raise SidecarValidationError(
            f"events[{i}].outcome must be one of {sorted(OUTCOMES)!r}, got {outcome!r}"
        )

    if "shots" not in ev:
        raise SidecarValidationError(f"events[{i}].shots is required for end events")
    shots = ev["shots"]
    if isinstance(shots, bool) or not isinstance(shots, int) or shots < 0:
        raise SidecarValidationError(f"events[{i}].shots must be a non-negative int")


def _validate_court_xy(v: Any, label: str) -> None:
    if not isinstance(v, list) or len(v) != 2:
        raise SidecarValidationError(f"{label} must be [x, y]")
    x, y = v
    for name, val in (("x", x), ("y", y)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise SidecarValidationError(f"{label}.{name} must be a finite number")


def _validate_tracks(tracks: dict[str, Any]) -> None:
    if "F" not in tracks:
        raise SidecarValidationError("tracks.F is required")
    f = tracks["F"]
    if isinstance(f, bool) or not isinstance(f, int) or f < 0:
        raise SidecarValidationError("tracks.F must be a non-negative int")

    if "shuttle_px" in tracks and tracks["shuttle_px"] is not None:
        arr = tracks["shuttle_px"]
        if not isinstance(arr, list):
            raise SidecarValidationError("tracks.shuttle_px must be an array")
        if len(arr) != f * 3:
            raise SidecarValidationError(
                f"tracks.shuttle_px length must be F*3={f * 3}, got {len(arr)}"
            )
        for j, x in enumerate(arr):
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
                raise SidecarValidationError(f"tracks.shuttle_px[{j}] must be a finite number")

    if "players" in tracks and tracks["players"] is not None:
        arr = tracks["players"]
        if not isinstance(arr, list):
            raise SidecarValidationError("tracks.players must be an array")
        if len(arr) != f * 4:
            raise SidecarValidationError(
                f"tracks.players length must be F*4={f * 4}, got {len(arr)}"
            )

    if "shuttle" in tracks and tracks["shuttle"] is not None:
        arr = tracks["shuttle"]
        if not isinstance(arr, list):
            raise SidecarValidationError("tracks.shuttle must be an array")
        if len(arr) not in (f * 3, f * 4):
            raise SidecarValidationError(
                f"tracks.shuttle length must be F*3 or F*4 ({f * 3} or {f * 4}), got {len(arr)}"
            )
