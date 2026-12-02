"""Expected goals (xG): the chance a shot is scored, from where it was taken.

A logistic regression on:

* the angle the goal mouth makes from the shot location (wide-open view = big angle)
* distance to the centre of the goal, and its log
* whether the shot was a header

It is deliberately small so it can be fitted on one tournament (~1,400 shots)
without overfitting. Event columns as for ``ExpectedThreat``; shots may carry
a ``header`` column (1.0 for headers).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

GOAL_WIDTH = 7.32
FEATURES = ("angle", "distance", "log_distance", "header")


def shot_features(x, y, header=None, pitch_length=105.0, pitch_width=68.0) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dx = np.maximum(pitch_length - x, 0.0)
    dy = np.abs(y - pitch_width / 2)
    dist = np.hypot(dx, dy)
    angle = np.arctan2(GOAL_WIDTH * dx, dx**2 + dy**2 - (GOAL_WIDTH / 2) ** 2)
    angle = np.where(angle < 0, angle + np.pi, angle)
    head = np.zeros_like(x) if header is None else np.nan_to_num(np.asarray(header, dtype=float))
    return np.column_stack([angle, dist, np.log1p(dist), head])


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class ExpectedGoals:
    """Logistic-regression xG model, fitted by Newton's method with a small L2 penalty."""

    l2: float = 1.0
    pitch_length: float = 105.0
    pitch_width: float = 68.0
    coef: np.ndarray | None = field(default=None, repr=False)
    mean: np.ndarray | None = field(default=None, repr=False)
    scale: np.ndarray | None = field(default=None, repr=False)

    def _design(self, F):
        Z = (F - self.mean) / self.scale
        return np.column_stack([np.ones(len(Z)), Z])

    def fit_arrays(self, x, y, goal, header=None, max_iter=50) -> "ExpectedGoals":
        F = shot_features(x, y, header, self.pitch_length, self.pitch_width)
        self.mean = F.mean(axis=0)
        self.scale = np.where(F.std(axis=0) > 0, F.std(axis=0), 1.0)
        X = self._design(F)
        t = np.nan_to_num(np.asarray(goal, dtype=float))
        w = np.zeros(X.shape[1])
        pen = np.full(X.shape[1], self.l2)
        pen[0] = 0.0  # don't shrink the intercept
        for _ in range(max_iter):
            p = _sigmoid(X @ w)
            grad = X.T @ (t - p) - pen * w
            H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(pen)
            step = np.linalg.solve(H, grad)
            w += step
            if np.max(np.abs(step)) < 1e-9:
                break
        self.coef = w
        return self

    def fit(self, events: Mapping[str, Any]) -> "ExpectedGoals":
        s = np.asarray(events["type"]).astype(str) == "shot"
        head = np.asarray(events["header"], dtype=float)[s] if "header" in events else None
        return self.fit_arrays(np.asarray(events["x"], dtype=float)[s],
                               np.asarray(events["y"], dtype=float)[s],
                               np.asarray(events["goal"], dtype=float)[s], head)

    def predict(self, x, y, header=None) -> np.ndarray:
        if self.coef is None:
            raise RuntimeError("Model is not fitted.")
        F = shot_features(x, y, header, self.pitch_length, self.pitch_width)
        return _sigmoid(self._design(F) @ self.coef)

    def predict_events(self, events: Mapping[str, Any]) -> np.ndarray:
        """xG for every shot; ``nan`` for other events."""
        s = np.asarray(events["type"]).astype(str) == "shot"
        out = np.full(len(s), np.nan)
        head = np.asarray(events["header"], dtype=float)[s] if "header" in events else None
        out[s] = self.predict(np.asarray(events["x"], dtype=float)[s],
                              np.asarray(events["y"], dtype=float)[s], head)
        return out


def log_loss(p, goal) -> float:
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    t = np.asarray(goal, dtype=float)
    return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))
