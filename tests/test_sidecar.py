import copy
import json
import math

import pytest

from rallycv import sidecar as sc


def _base(n=4, F=3):
    meta = {"schema": "0.3", "fps": 60, "dur": 10.0, "video_hash": "a1b2c3d4e5f6",
            "H_court": [1, 0, 0, 0, 1, 0, 0, 0, 1], "n_players": n, "focus_team": "A",
            "calib": {"n_pts": 9, "rms_px": 1.4, "loo_rms_px": 2.9, "sigma_px": 4.0,
                      "err_m_side0": 0.18, "err_m_side1": 1.35, "low_precision": [1]}}
    if n == 4:
        meta["roster"] = [{"slot": 0, "team": "A", "name": "yuito"},
                          {"slot": 1, "team": "A", "name": "partner"},
                          {"slot": 2, "team": "B", "name": "opp1"},
                          {"slot": 3, "team": "B", "name": "opp2"}]
    tracks = {"F": F, "players_conf": [0.9] * (F * 4), "players_err": [0.2] * (F * 4),
              "shuttle_px": [1.0, 2.0, 0.5] * F}
    if n == 4:
        tracks["players_d"] = [1.0] * (F * 8)
        tracks["players_d"][3] = math.nan
    else:
        tracks["players"] = [1.0] * (F * 4)
    events = [
        {"t": 3.42, "p": 0, "h": 1, "s": "unknown", "from": [4.1, 2.9], "to": [1.2, 10.8],
         "to_src": "next_hitter", "pos": [1.0, 2.0, None, None, 3.0, 9.0, 4.0, 10.0]},
        {"t": 3.87, "type": "end", "rally": 0, "winner": 0, "outcome": "WIN", "shots": 5},
        {"t": 3.42, "type": "flag", "rule": "R2", "team": "A", "slots": [0, 1], "rally": 0,
         "shot": 3, "clip": [1.42, 5.42], "metrics": {"dist": 0.8}, "msg": "A ペアの間隔 0.8 m"},
    ]
    if n == 2:
        events[0].pop("h")
        events[0]["pos"] = [1.0, 2.0, 3.0, 9.0]
        events[2]["slots"] = [0]
    return {"meta": meta, "events": events, "tracks": tracks}


def test_valid_doubles():
    sc.validate(_base())


def test_valid_singles():
    sc.validate(_base(n=2))


def _bad(mut):
    o = _base()
    mut(o)
    with pytest.raises(sc.SidecarError) as ei:
        sc.validate(o)
    return ei.value.problems


@pytest.mark.parametrize("mut,frag", [
    (lambda o: o["meta"].update(schema="0.2"), "meta.schema"),
    (lambda o: o["meta"].update(video_hash="xyz"), "video_hash"),
    (lambda o: o["meta"].update(n_players=3), "n_players"),
    (lambda o: o["meta"].pop("roster"), "roster"),
    (lambda o: o["meta"]["roster"][1].update(slot=0), "重複"),
    (lambda o: o["meta"]["roster"][2].update(team="A"), "team A に属さない"),
    (lambda o: o["meta"].update(H_court=[2, 0, 0, 0, 1, 0, 0, 0, 2]), "h33"),
    (lambda o: o["meta"]["calib"].update(low_precision=[2]), "low_precision"),
    (lambda o: o["events"][0].update(h=4), ".h"),
    (lambda o: o["events"][0].update(s="lob"), ".s"),
    (lambda o: o["events"][0].update(to_src="guess"), "to_src"),
    (lambda o: o["events"][0].update(pos=[1.0] * 7), ".pos"),
    (lambda o: o["events"][1].update(t=3.0), "単調増加"),
    (lambda o: o["events"][1].update(outcome="LOSE"), "outcome"),
    (lambda o: o["events"][2].update(clip=[5.0, 1.0]), "clip"),
    (lambda o: o["events"][2].update(metrics={}), "metrics"),
    (lambda o: o["events"].append({"t": 4.0, "type": "zzz"}), "未知"),
    (lambda o: o["events"][0].update(t=11.0), "0 ≤ t ≤ dur"),
    (lambda o: o["tracks"].update(F=4), "長さ"),
    (lambda o: o["tracks"]["players_conf"].__setitem__(0, math.nan), "NaN"),
    (lambda o: o["tracks"]["players_conf"].__setitem__(0, 1.5), "範囲外"),
    (lambda o: o["tracks"]["shuttle_px"].__setitem__(0, math.nan), "NaN"),
    (lambda o: o["tracks"].update(players=[0.0] * 12), "n_players=2 のときのみ"),
])
def test_invalid(mut, frag):
    probs = _bad(mut)
    assert any(frag in p for p in probs), probs


def test_flag_not_subject_to_monotonic():
    o = _base()
    o["events"].append(copy.deepcopy(o["events"][2]))  # end より前の t の flag を末尾に追加
    sc.validate(o)


def test_write_rejects_nan_json(tmp_path):
    # NaN を含む players_d は validate は通るが、不正 JSON を書かないため write は拒否する(TODO.md Q1)
    with pytest.raises(ValueError):
        sc.write(tmp_path / "x.json", _base())


def test_write_roundtrip(tmp_path):
    o = _base(n=2)
    p = sc.write(tmp_path / "out" / "x.sidecar.json", o)
    assert sc.read(p) == json.loads(json.dumps(o))
