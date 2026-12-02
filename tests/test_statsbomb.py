import numpy as np

from xt.statsbomb import convert

EVENTS = [
    {"type": {"name": "Starting XI"}},
    {"type": {"name": "Pass"}, "location": [60, 40],
     "pass": {"end_location": [90, 30]}},                                # complete
    {"type": {"name": "Pass"}, "location": [90, 30],
     "pass": {"end_location": [110, 40], "outcome": {"name": "Incomplete"}}},
    {"type": {"name": "Pass"}, "location": [120, 0],
     "pass": {"end_location": [110, 40], "type": {"name": "Corner"}}},   # set piece
    {"type": {"name": "Carry"}, "location": [90, 30],
     "carry": {"end_location": [100, 35]}},
    {"type": {"name": "Shot"}, "location": [108, 40],
     "shot": {"outcome": {"name": "Goal"}, "type": {"name": "Open Play"}}},
    {"type": {"name": "Shot"}, "location": [108, 40],
     "shot": {"outcome": {"name": "Goal"}, "type": {"name": "Penalty"}}},
    {"type": {"name": "Shot"}, "location": [100, 20],
     "shot": {"outcome": {"name": "Saved"}, "type": {"name": "Open Play"}}},
]


def test_convert_open_play():
    ev = convert(EVENTS)
    assert list(ev["type"]) == ["move", "move", "move", "shot", "shot"]
    assert list(ev["success"][:3]) == [1.0, 0.0, 1.0]
    assert list(ev["goal"][3:]) == [1.0, 0.0]
    # 120 x 80 rescaled to 105 x 68.
    assert ev["x"][0] == 60 * 105 / 120
    assert ev["y"][0] == 40 * 68 / 80
    assert ev["end_x"][0] == 90 * 105 / 120
    assert np.isnan(ev["end_x"][3])


def test_convert_with_set_pieces():
    ev = convert(EVENTS, open_play_only=False)
    assert (ev["type"] == "move").sum() == 4
    assert (ev["type"] == "shot").sum() == 3


def test_parse_pair_and_presets():
    import argparse
    import pytest
    from xt.statsbomb import PRESETS, _parse_pair

    assert _parse_pair("55:282") == (55, 282)
    with pytest.raises(argparse.ArgumentTypeError):
        _parse_pair("55")
    assert all(len(p) == 2 for pairs in PRESETS.values() for p in pairs)


def test_convert_keeps_player_and_team():
    ev = [{"type": {"name": "Carry"}, "location": [10, 10], "carry": {"end_location": [20, 10]},
           "player": {"name": "A"}, "team": {"name": "T"}}]
    out = convert(ev, match_id=7)
    assert out["player"][0] == "A" and out["team"][0] == "T" and out["match_id"][0] == 7
