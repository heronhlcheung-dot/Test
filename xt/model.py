"""Expected Threat (xT) model.

Implements the Markov-chain formulation of Expected Threat introduced by
Karun Singh (2018). The pitch is split into an ``L x W`` grid of zones. For
a player in possession in zone ``z``, the value of that position is:

    xT(z) = s(z) * g(z)  +  m(z) * sum_{z'} T(z -> z') * xT(z')

where

* ``s(z)``  - probability the player shoots from ``z``
* ``g(z)``  - probability a shot from ``z`` is scored
* ``m(z)``  - probability the player moves the ball (pass / carry)
* ``T(z -> z')`` - probability a move from ``z`` *successfully* ends in ``z'``.
  Rows of ``T`` sum to the move-success rate of ``z``; failed moves lose
  possession and contribute zero value.

Because ``s + m = 1`` and every row of ``T`` sums to at most one, the system
is a contraction and has a unique fixed point. We provide both Singh's
value iteration and an exact linear solve.

Coordinate convention: every event is expressed from the perspective of the
team in possession, attacking from ``x = 0`` towards ``x = length``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

MOVE = "move"
SHOT = "shot"


@dataclass
class ExpectedThreat:
    """Grid-based Expected Threat model.

    Parameters
    ----------
    l, w:
        Number of zones along the pitch length (x) and width (y).
        Singh's original model uses 16 x 12.
    pitch_length, pitch_width:
        Pitch dimensions in the units of your event coordinates.
    goal_prior_shots, goal_prior_rate:
        Beta-prior smoothing for the per-zone scoring probability. Each zone
        behaves as if it had already seen ``goal_prior_shots`` extra shots
        scored at the league-wide rate (or ``goal_prior_rate`` if given).
        This stops zones with one lucky shot getting ``g = 1``. Set
        ``goal_prior_shots=0`` for the raw empirical rate.
    """

    l: int = 16
    w: int = 12
    pitch_length: float = 105.0
    pitch_width: float = 68.0
    goal_prior_shots: float = 2.0
    goal_prior_rate: float | None = None

    # Fitted quantities (shape (w, l) for grids, (w*l, w*l) for T).
    shot_prob: np.ndarray | None = field(default=None, repr=False)
    move_prob: np.ndarray | None = field(default=None, repr=False)
    goal_prob: np.ndarray | None = field(default=None, repr=False)
    transition: np.ndarray | None = field(default=None, repr=False)
    xt: np.ndarray | None = field(default=None, repr=False)
    heatmaps: list[np.ndarray] = field(default_factory=list, repr=False)

    # ------------------------------------------------------------------ grid
    @property
    def n_zones(self) -> int:
        return self.l * self.w

    def zone_index(self, x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
        """Map pitch coordinates to (row, col) = (y-bin, x-bin) indices.

        Points on or outside the touchline are clipped into the edge zones.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        col = np.floor(x / self.pitch_length * self.l).astype(int)
        row = np.floor(y / self.pitch_width * self.w).astype(int)
        return np.clip(row, 0, self.w - 1), np.clip(col, 0, self.l - 1)

    def flat_index(self, x: Any, y: Any) -> np.ndarray:
        row, col = self.zone_index(x, y)
        return row * self.l + col

    # ------------------------------------------------------------- fitting
    def fit(
        self,
        events: Mapping[str, Any],
        method: str = "solve",
        max_iter: int = 200,
        tol: float = 1e-8,
        goal_column: str = "goal",
    ) -> "ExpectedThreat":
        """Estimate the model from event data.

        ``events`` is any column mapping (dict of arrays or pandas DataFrame)
        with columns:

        * ``type``      - ``"move"`` (pass, carry, dribble, cross...) or ``"shot"``
        * ``x``, ``y``  - start location
        * ``end_x``, ``end_y`` - end location (only used for moves)
        * ``success``   - for moves: was possession retained at the end location
        * ``goal``      - for shots: was it scored

        ``goal_column`` picks the column used for the scoring chance ``g``.
        Pass ``"xg"`` to use an expected-goals model's value for each shot
        instead of whether it went in: far less noisy in zones with few shots.

        ``method`` is ``"solve"`` (exact linear solve) or ``"iterate"``
        (Singh's value iteration, which also records ``self.heatmaps``,
        the xT surface after each iteration).
        """
        etype = np.asarray(events["type"]).astype(str)
        x = np.asarray(events["x"], dtype=float)
        y = np.asarray(events["y"], dtype=float)

        is_shot = etype == SHOT
        is_move = etype == MOVE
        if not (is_shot | is_move).all():
            bad = sorted(set(etype[~(is_shot | is_move)]))
            raise ValueError(f"Unknown event types {bad}; use 'move' or 'shot'.")

        n = self.n_zones
        start = self.flat_index(x, y)

        shots = np.bincount(start[is_shot], minlength=n).astype(float)
        moves = np.bincount(start[is_move], minlength=n).astype(float)
        actions = shots + moves

        goal = np.nan_to_num(np.asarray(events[goal_column], dtype=float)[is_shot])
        goals = np.bincount(start[is_shot], weights=goal, minlength=n).astype(float)

        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(actions > 0, shots / actions, 0.0)
            m = np.where(actions > 0, moves / actions, 0.0)

        prior_rate = self.goal_prior_rate
        if prior_rate is None:
            prior_rate = goals.sum() / shots.sum() if shots.sum() > 0 else 0.0
        a = self.goal_prior_shots
        denom = shots + a
        with np.errstate(invalid="ignore", divide="ignore"):
            g = np.where(denom > 0, (goals + a * prior_rate) / denom, 0.0)

        # Transition matrix: count successful moves start -> end, normalise by
        # *all* moves from the start zone (failed moves = possession lost).
        success = np.asarray(events["success"], dtype=float)[is_move]
        success = np.nan_to_num(success).astype(bool)
        mv_start = start[is_move][success]
        mv_end = self.flat_index(
            np.asarray(events["end_x"], dtype=float)[is_move][success],
            np.asarray(events["end_y"], dtype=float)[is_move][success],
        )
        T = np.zeros((n, n))
        np.add.at(T, (mv_start, mv_end), 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            T = np.where(moves[:, None] > 0, T / moves[:, None], 0.0)

        self.shot_prob = s.reshape(self.w, self.l)
        self.move_prob = m.reshape(self.w, self.l)
        self.goal_prob = g.reshape(self.w, self.l)
        self.transition = T

        if method == "solve":
            self.xt = self._solve().reshape(self.w, self.l)
            self.heatmaps = [self.xt.copy()]
        elif method == "iterate":
            self._iterate(max_iter=max_iter, tol=tol)
        else:
            raise ValueError("method must be 'solve' or 'iterate'")
        return self

    def _payoff(self) -> np.ndarray:
        return (self.shot_prob * self.goal_prob).ravel()

    def _solve(self) -> np.ndarray:
        m = self.move_prob.ravel()
        A = np.eye(self.n_zones) - m[:, None] * self.transition
        return np.linalg.solve(A, self._payoff())

    def _iterate(self, max_iter: int, tol: float) -> None:
        m = self.move_prob.ravel()
        payoff = self._payoff()
        xt = np.zeros(self.n_zones)
        self.heatmaps = [xt.reshape(self.w, self.l).copy()]
        for _ in range(max_iter):
            new = payoff + m * (self.transition @ xt)
            self.heatmaps.append(new.reshape(self.w, self.l).copy())
            delta = np.max(np.abs(new - xt))
            xt = new
            if delta < tol:
                break
        self.xt = xt.reshape(self.w, self.l)

    # ------------------------------------------------------------- scoring
    def _check_fitted(self) -> None:
        if self.xt is None:
            raise RuntimeError("Model is not fitted; call fit() or load() first.")

    def value(self, x: Any, y: Any) -> np.ndarray:
        """xT of the zone containing each (x, y)."""
        self._check_fitted()
        row, col = self.zone_index(x, y)
        return self.xt[row, col]

    def value_interpolated(self, x: Any, y: Any) -> np.ndarray:
        """Bilinearly interpolated xT, giving a smooth surface across zones."""
        self._check_fitted()
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        # Position in units of zone centres.
        cx = np.clip(x / self.pitch_length * self.l - 0.5, 0, self.l - 1)
        cy = np.clip(y / self.pitch_width * self.w - 0.5, 0, self.w - 1)
        x0 = np.floor(cx).astype(int)
        y0 = np.floor(cy).astype(int)
        x1 = np.minimum(x0 + 1, self.l - 1)
        y1 = np.minimum(y0 + 1, self.w - 1)
        fx = cx - x0
        fy = cy - y0
        g = self.xt
        top = g[y0, x0] * (1 - fx) + g[y0, x1] * fx
        bot = g[y1, x0] * (1 - fx) + g[y1, x1] * fx
        return top * (1 - fy) + bot * fy

    def rate(
        self,
        events: Mapping[str, Any],
        penalise_failures: bool = False,
        interpolate: bool = False,
    ) -> np.ndarray:
        """xT added by each move: ``xT(end) - xT(start)``.

        Shots and other non-move events get ``nan``. Failed moves get ``0``
        by default (Singh's convention), or ``-xT(start)`` when
        ``penalise_failures`` is true, i.e. the threat that was given away.
        """
        self._check_fitted()
        f = self.value_interpolated if interpolate else self.value
        etype = np.asarray(events["type"]).astype(str)
        is_move = etype == MOVE
        success = np.nan_to_num(np.asarray(events["success"], dtype=float)).astype(bool)

        start_v = f(events["x"], events["y"])
        end_x = np.nan_to_num(np.asarray(events["end_x"], dtype=float))
        end_y = np.nan_to_num(np.asarray(events["end_y"], dtype=float))
        end_v = f(end_x, end_y)

        out = np.full(len(etype), np.nan)
        ok = is_move & success
        out[ok] = end_v[ok] - start_v[ok]
        failed = is_move & ~success
        out[failed] = -start_v[failed] if penalise_failures else 0.0
        return out

    # ------------------------------------------------------------- persist
    def to_dict(self) -> dict:
        self._check_fitted()
        return {
            "l": self.l,
            "w": self.w,
            "pitch_length": self.pitch_length,
            "pitch_width": self.pitch_width,
            "xt": self.xt.tolist(),
        }

    def save(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh)

    @classmethod
    def load(cls, path: str) -> "ExpectedThreat":
        with open(path) as fh:
            d = json.load(fh)
        model = cls(
            l=d["l"], w=d["w"],
            pitch_length=d["pitch_length"], pitch_width=d["pitch_width"],
        )
        model.xt = np.asarray(d["xt"], dtype=float)
        return model

    # ------------------------------------------------------------- display
    def to_text(self, grid: np.ndarray | None = None, decimals: int = 3) -> str:
        """Render a grid as text, attacking left -> right."""
        grid = self.xt if grid is None else grid
        if grid is None:
            raise RuntimeError("Nothing to render; fit the model first.")
        rows = [" ".join(f"{v:.{decimals}f}" for v in r) for r in grid[::-1]]
        return "\n".join(rows) + "\n" + "attacking direction  --->".rjust(len(rows[0]))
