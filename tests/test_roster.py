import pytest

from rallycv import roster

OK = {
    "focus_team": "A",
    "players": [{"slot": 0, "team": "A", "name": "yuito"}, {"slot": 1, "team": "A", "name": "partner"},
                {"slot": 2, "team": "B", "name": "opp1"}, {"slot": 3, "team": "B", "name": "opp2"}],
    "seeds": [{"t": 940.0, "points": {0: [1, 2], 1: [3, 4], 2: [5, 6], 3: [7, 8]}},
              {"t": 5.0, "points": {"0": [1, 2], "1": [3, 4], "2": [5, 6], "3": [7, 8]}}],
    "swaps": [{"t": 312.4, "slots": [0, 1]}],
}


def test_parse_ok():
    r = roster.parse(OK)
    assert r.n == 4 and r.name(2) == "opp1" and r.team(1) == "A"
    assert [s.t for s in r.seeds] == [5.0, 940.0]          # 時刻順に並べ替える
    assert r.seeds[0].points[3] == (7.0, 8.0)               # キーが文字列でも可
    assert r.swaps[0].slots == (0, 1)


@pytest.mark.parametrize("mut,frag", [
    (lambda d: d.update(focus_team="C"), "focus_team"),
    (lambda d: d["players"][2].update(team="A"), "属さない"),
    (lambda d: d["players"][1].update(slot=0), "重複"),
    (lambda d: d.update(seeds=[]), "seeds"),
    (lambda d: d["seeds"][0]["points"].pop(3), "全スロット"),
    (lambda d: d["swaps"][0].update(slots=[0, 0]), "swaps"),
])
def test_parse_bad(mut, frag):
    import copy
    d = copy.deepcopy(OK)
    mut(d)
    with pytest.raises(roster.RosterError, match=frag):
        roster.parse(d)
