import numpy as np
import pytest

from xt import ExpectedThreat, generate_events


@pytest.fixture(scope="module")
def events():
    return generate_events(n_possessions=6000, seed=1)


@pytest.fixture(scope="module")
def model(events):
    return ExpectedThreat().fit(events)


def test_probabilities_are_valid(model):
    assert np.allclose((model.shot_prob + model.move_prob)[model.move_prob + model.shot_prob > 0], 1)
    assert ((model.goal_prob >= 0) & (model.goal_prob <= 1)).all()
    row_sums = model.transition.sum(axis=1)
    assert (row_sums <= 1 + 1e-12).all()


def test_xt_bounded_and_increases_towards_goal(model):
    assert ((model.xt >= 0) & (model.xt <= 1)).all()
    mid = model.w // 2
    assert model.xt[mid, -1] > model.xt[mid, model.l // 2] > model.xt[mid, 0]
    # Central zones near goal beat the corner flag.
    assert model.xt[mid, -1] > model.xt[0, -1]


def test_iterate_matches_solve(events, model):
    it = ExpectedThreat().fit(events, method="iterate", max_iter=500, tol=1e-12)
    assert np.allclose(it.xt, model.xt, atol=1e-9)
    assert len(it.heatmaps) > 2


def test_fixed_point(model):
    xt = model.xt.ravel()
    rhs = model._payoff() + model.move_prob.ravel() * (model.transition @ xt)
    assert np.allclose(xt, rhs)


def test_hand_computed_two_zone_case():
    # 2x1 grid: zone 0 (own half), zone 1 (final half).
    ev = {
        "type":    ["move", "move", "move", "shot", "shot", "move"],
        "x":       [10, 10, 10, 90, 90, 90],
        "y":       [30, 30, 30, 30, 30, 30],
        "end_x":   [90, 90, 20, np.nan, np.nan, 20],
        "end_y":   [30, 30, 30, np.nan, np.nan, 30],
        "success": [1, 1, 0, np.nan, np.nan, 1],
        "goal":    [np.nan, np.nan, np.nan, 1, 0, np.nan],
    }
    m = ExpectedThreat(l=2, w=1, pitch_length=100, pitch_width=60, goal_prior_shots=0).fit(ev)
    # Zone 1: s=2/3, g=1/2, m=1/3, T(1->0)=1.  Zone 0: s=0, m=1, T(0->1)=2/3.
    # xt1 = 1/3 + 1/3*xt0 ; xt0 = 2/3*xt1  ->  xt1 = 1/3 / (1 - 2/9) = 3/7
    assert m.xt[0, 1] == pytest.approx(3 / 7)
    assert m.xt[0, 0] == pytest.approx(2 / 7)


def test_rate_actions(model):
    ev = {
        "type": np.array(["move", "move", "shot"], dtype=object),
        "x": [20.0, 80.0, 100.0], "y": [34.0, 34.0, 34.0],
        "end_x": [80.0, 20.0, np.nan], "end_y": [34.0, 34.0, np.nan],
        "success": [1.0, 0.0, np.nan], "goal": [np.nan, np.nan, 1.0],
    }
    r = model.rate(ev)
    assert r[0] > 0
    assert r[1] == 0
    assert np.isnan(r[2])
    assert model.rate(ev, penalise_failures=True)[1] < 0
    assert model.rate(ev, interpolate=True)[0] > 0


def test_save_load_roundtrip(tmp_path, model):
    p = tmp_path / "xt.json"
    model.save(str(p))
    loaded = ExpectedThreat.load(str(p))
    assert np.allclose(loaded.xt, model.xt)
    assert loaded.value(100, 34) == pytest.approx(model.value(100, 34))


def test_unknown_event_type_rejected():
    ev = {"type": ["tackle"], "x": [1], "y": [1], "end_x": [1], "end_y": [1],
          "success": [1], "goal": [0]}
    with pytest.raises(ValueError):
        ExpectedThreat().fit(ev)
