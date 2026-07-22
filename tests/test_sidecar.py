"""Unit tests for sidecar.validate (schema v0.2)."""

from __future__ import annotations

import pytest

from rallycv.sidecar import SCHEMA_VERSION, SidecarValidationError, validate


def _minimal_ok(**overrides):
    obj = {
        "meta": {
            "schema": SCHEMA_VERSION,
            "fps": 30,
            "dur": 10.0,
            "video_hash": "a1b2c3d4e5f6",
        },
        "events": [
            {"t": 1.0, "s": "unknown"},
            {
                "t": 2.0,
                "type": "end",
                "rally": 0,
                "winner": None,
                "outcome": "",
                "shots": 1,
            },
        ],
        "tracks": {
            "F": 2,
            "shuttle_px": [100.0, 200.0, 0.9, 110.0, 210.0, 0.8],
        },
    }
    obj.update(overrides)
    return obj


def test_validate_minimal_ok():
    validate(_minimal_ok())


def test_validate_full_hit_fields():
    obj = _minimal_ok()
    obj["events"] = [
        {
            "t": 1.0,
            "p": 0,
            "s": "smash",
            "from": [4.1, 2.9],
            "to": [1.2, 10.8],
            "f": 0.45,
        },
        {
            "t": 3.0,
            "type": "end",
            "rally": 0,
            "winner": 0,
            "outcome": "WIN",
            "shots": 1,
        },
    ]
    validate(obj)


def test_validate_rejects_bad_schema():
    obj = _minimal_ok()
    obj["meta"]["schema"] = "0.1"
    with pytest.raises(SidecarValidationError, match="schema"):
        validate(obj)


def test_validate_rejects_non_monotonic_t():
    obj = _minimal_ok()
    obj["events"] = [
        {"t": 2.0, "s": "unknown"},
        {"t": 1.0, "s": "unknown"},
    ]
    with pytest.raises(SidecarValidationError, match="non-decreasing"):
        validate(obj)


def test_validate_rejects_shuttle_px_length_mismatch():
    obj = _minimal_ok()
    obj["tracks"]["shuttle_px"] = [1.0, 2.0, 3.0]  # F=2 expects 6
    with pytest.raises(SidecarValidationError, match="shuttle_px"):
        validate(obj)


def test_validate_rejects_bad_outcome():
    obj = _minimal_ok()
    obj["events"][1]["outcome"] = "FAULT"
    with pytest.raises(SidecarValidationError, match="outcome"):
        validate(obj)


def test_validate_rejects_bad_stroke():
    obj = _minimal_ok()
    obj["events"][0]["s"] = "lob"
    with pytest.raises(SidecarValidationError, match="events\\[0\\]\\.s"):
        validate(obj)


def test_validate_shuttle_f3_ok():
    obj = _minimal_ok()
    obj["tracks"]["shuttle"] = [1.0, 2.0, 1.0, 1.1, 2.1, 1.0]
    validate(obj)


def test_validate_players_length():
    obj = _minimal_ok()
    obj["tracks"]["players"] = [0.0] * 7
    with pytest.raises(SidecarValidationError, match="players"):
        validate(obj)


def test_validate_h_court():
    obj = _minimal_ok()
    obj["meta"]["H_court"] = list(range(9))
    validate(obj)
    obj["meta"]["H_court"] = [1, 2, 3]
    with pytest.raises(SidecarValidationError, match="H_court"):
        validate(obj)
