import numpy as np
import pytest

from xt import ExpectedGoals, ExpectedThreat, generate_events
from xt.xg import log_loss


@pytest.fixture(scope="module")
def events():
    return generate_events(n_possessions=8000, seed=3)


def test_xg_prefers_close_central_shots(events):
    m = ExpectedGoals().fit(events)
    near, far, wide = m.predict([99, 80, 99], [34, 34, 5])
    assert near > far and near > wide
    assert 0 < far < near < 1


def test_xg_headers_lower():
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.uniform(85, 104, n); y = rng.uniform(20, 48, n)
    head = (rng.random(n) < 0.3).astype(float)
    p = 1 / (1 + np.exp(-(2 - 0.15 * (105 - x) - 1.0 * head)))
    goal = (rng.random(n) < p).astype(float)
    m = ExpectedGoals().fit_arrays(x, y, goal, head)
    assert m.predict([100], [34], [1.0])[0] < m.predict([100], [34], [0.0])[0]


def test_xg_beats_constant_rate(events):
    m = ExpectedGoals().fit(events)
    s = events["type"] == "shot"
    goal = events["goal"][s].astype(float)
    assert log_loss(m.predict_events(events)[s], goal) < log_loss(np.full(s.sum(), goal.mean()), goal)
    assert np.isnan(m.predict_events(events)[~s]).all()


def test_xt_with_xg_goal_column(events):
    ev = dict(events)
    ev["xg"] = ExpectedGoals().fit(events).predict_events(events)
    a = ExpectedThreat().fit(events)
    b = ExpectedThreat().fit(ev, goal_column="xg")
    assert np.corrcoef(a.xt.ravel(), b.xt.ravel())[0, 1] > 0.95
    assert not np.allclose(a.xt, b.xt)
