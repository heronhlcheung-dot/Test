"""Synthetic football event generator.

Produces possession sequences that look roughly like real football so the
model can be demonstrated and tested without a data licence. It is *not* a
substitute for real event data (StatsBomb open data, Wyscout, Opta...).
"""

from __future__ import annotations

import numpy as np


def _shot_goal_prob(x, y, length, width):
    """Simple distance/angle xG curve to the goal at (length, width/2)."""
    goal_w = 7.32
    dx = length - x
    dy = np.abs(y - width / 2)
    dist = np.hypot(dx, dy)
    # Angle subtended by the goal mouth.
    a = np.arctan2(goal_w * dx, dx**2 + dy**2 - (goal_w / 2) ** 2)
    a = np.where(a < 0, a + np.pi, a)
    logit = -1.2 + 1.6 * a - 0.11 * dist
    return 1 / (1 + np.exp(-logit))


def generate_events(
    n_possessions: int = 20000,
    length: float = 105.0,
    width: float = 68.0,
    seed: int | None = 0,
) -> dict[str, np.ndarray]:
    """Simulate possessions and return a column dict of events."""
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("type", "x", "y", "end_x", "end_y", "success", "goal")}

    for _ in range(n_possessions):
        x = rng.uniform(0, length * 0.6)
        y = rng.uniform(0, width)
        for _ in range(40):
            dx = length - x
            dist = np.hypot(dx, y - width / 2)
            # Shot more likely close to goal and centrally.
            p_shot = 0.55 * np.exp(-dist / 12) if dx < 35 else 0.0
            if rng.random() < p_shot:
                scored = rng.random() < _shot_goal_prob(x, y, length, width)
                cols["type"].append("shot")
                cols["x"].append(x); cols["y"].append(y)
                cols["end_x"].append(np.nan); cols["end_y"].append(np.nan)
                cols["success"].append(np.nan); cols["goal"].append(float(scored))
                break

            # Move: drift forward and towards the centre, with noise.
            ex = x + rng.normal(6.0, 12.0)
            ey = y + rng.normal(0.15 * (width / 2 - y), 9.0)
            ex = float(np.clip(ex, 0, length))
            ey = float(np.clip(ey, 0, width))
            # Harder to keep the ball deep in the opponent's half and on long moves.
            move_len = np.hypot(ex - x, ey - y)
            p_ok = 0.9 - 0.004 * move_len - 0.25 * (ex / length) ** 2
            ok = rng.random() < p_ok
            cols["type"].append("move")
            cols["x"].append(x); cols["y"].append(y)
            cols["end_x"].append(ex); cols["end_y"].append(ey)
            cols["success"].append(float(ok)); cols["goal"].append(np.nan)
            if not ok:
                break
            x, y = ex, ey

    return {
        k: np.asarray(v, dtype=object if k == "type" else float)
        for k, v in cols.items()
    }
