import numpy as np

from xt.wyscout import convert

MATCH = {
    "teams": {"1": {"name": "Home"}},
    "players": {"1": [{"playerId": 9, "player": {"firstName": "Mathias",
                                                  "lastName": "J\\u00f8rgensen"}}]},
    "events": [
        {"eventName": "Pass", "subEventName": "Simple pass", "tags": [{"id": 1801}],
         "positions": [{"x": 50, "y": 50}, {"x": 80, "y": 40}], "playerId": 9, "teamId": 1, "matchId": 5},
        {"eventName": "Pass", "subEventName": "Cross", "tags": [{"id": 1802}],
         "positions": [{"x": 80, "y": 10}, {"x": 95, "y": 50}], "playerId": 9, "teamId": 1, "matchId": 5},
        {"eventName": "Others on the ball", "subEventName": "Acceleration", "tags": [{"id": 1801}],
         "positions": [{"x": 40, "y": 30}, {"x": 60, "y": 30}], "playerId": 9, "teamId": 1, "matchId": 5},
        {"eventName": "Others on the ball", "subEventName": "Touch", "tags": [],
         "positions": [{"x": 40, "y": 30}, {"x": 41, "y": 30}], "playerId": 9, "teamId": 1, "matchId": 5},
        {"eventName": "Shot", "subEventName": "Shot", "tags": [{"id": 101}, {"id": 1801}],
         "positions": [{"x": 90, "y": 50}, {"x": 100, "y": 100}], "playerId": 9, "teamId": 1, "matchId": 5},
        {"eventName": "Free Kick", "subEventName": "Penalty", "tags": [{"id": 101}],
         "positions": [{"x": 89, "y": 50}, {"x": 100, "y": 100}], "playerId": 9, "teamId": 1, "matchId": 5},
        {"eventName": "Free Kick", "subEventName": "Corner", "tags": [{"id": 1801}],
         "positions": [{"x": 100, "y": 0}, {"x": 92, "y": 50}], "playerId": 9, "teamId": 1, "matchId": 5},
    ],
}


def test_convert_open_play():
    ev = convert(MATCH)
    assert list(ev["type"]) == ["move", "move", "move", "shot"]
    assert list(ev["success"][:3]) == [1.0, 0.0, 1.0]
    assert ev["goal"][3] == 1.0
    assert ev["x"][0] == 50 * 1.05 and ev["y"][0] == 50 * 0.68
    assert ev["end_x"][0] == 80 * 1.05
    assert np.isnan(ev["end_x"][3])
    assert ev["player"][0] == "Mathias Jørgensen"
    assert ev["team"][0] == "Home" and ev["match_id"][0] == 5


def test_convert_with_set_pieces():
    ev = convert(MATCH, open_play_only=False)
    assert (ev["type"] == "shot").sum() == 2
    assert (ev["type"] == "move").sum() == 4


def test_estimate_minutes():
    from xt.wyscout import estimate_minutes
    ev = [
        {"playerId": 1, "matchPeriod": "1H", "eventSec": 120},
        {"playerId": 1, "matchPeriod": "2H", "eventSec": 2900},   # 93.3'
        {"playerId": 2, "matchPeriod": "1H", "eventSec": 200},
        {"playerId": 2, "matchPeriod": "2H", "eventSec": 600},    # off around 55'
        {"playerId": 3, "matchPeriod": "2H", "eventSec": 1500},   # on around 70'
        {"playerId": 3, "matchPeriod": "2H", "eventSec": 2800},
    ]
    m = estimate_minutes(ev)
    end = 45 + 2900 / 60
    assert m[1] == end
    assert m[2] == 55.0
    assert m[3] == end - (45 + 25)


def test_convert_header_flag():
    ev = convert(MATCH)
    shot = ev["type"] == "shot"
    assert ev["header"][shot][0] == 0.0
