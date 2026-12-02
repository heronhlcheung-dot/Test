"""Convert StatsBomb open data into the event format ``ExpectedThreat.fit`` expects.

StatsBomb open data: https://github.com/statsbomb/open-data (free, but read
their licence and credit StatsBomb if you publish anything made from it).

StatsBomb details that matter here:

* The pitch is 120 x 80 with the origin at the top-left corner.
* Every event is already from the acting team's point of view, attacking
  towards ``x = 120``, so no direction flipping is needed.
* A ``Pass`` with no ``pass.outcome`` is complete; any outcome (Incomplete,
  Out, Pass Offside, Unknown, Injury Clearance) means possession was lost.
* A ``Carry`` has no outcome; StatsBomb only records carries that the
  player finished with the ball, so they count as successful.

Usage from the command line (World Cup 2022 = competition 43, season 106):

    python -m xt.statsbomb --competition 43 --season 106 --out xt_wc2022.json
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from typing import Iterable

import numpy as np

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
SB_LENGTH, SB_WIDTH = 120.0, 80.0

# Restarts that aren't open play. Singh's model is built on open play only.
SET_PIECE_PASS_TYPES = {"Corner", "Free Kick", "Goal Kick", "Kick Off", "Throw-in"}
SET_PIECE_SHOT_TYPES = {"Penalty", "Free Kick", "Corner", "Kick Off"}


# --------------------------------------------------------------- loading
def _get_json(path: str, cache_dir: str | None):
    """Read ``data/<path>`` from a local cache, else download it."""
    if cache_dir:
        local = os.path.join(cache_dir, path)
        if os.path.exists(local):
            with open(local, encoding="utf-8") as fh:
                return json.load(fh)
    with urllib.request.urlopen(f"{BASE_URL}/{path}", timeout=60) as resp:
        raw = resp.read()
    if cache_dir:
        os.makedirs(os.path.dirname(local), exist_ok=True)
        with open(local, "wb") as fh:
            fh.write(raw)
    return json.loads(raw)


def competitions(cache_dir: str | None = None) -> list[dict]:
    """All competitions/seasons in the open data, with their ids."""
    return _get_json("competitions.json", cache_dir)


def match_ids(competition_id: int, season_id: int, cache_dir: str | None = None) -> list[int]:
    matches = _get_json(f"matches/{competition_id}/{season_id}.json", cache_dir)
    return [m["match_id"] for m in matches]


def load_match_events(match_id: int, cache_dir: str | None = None) -> list[dict]:
    """Raw StatsBomb events for one match (a list of JSON objects)."""
    return _get_json(f"events/{match_id}.json", cache_dir)


# ------------------------------------------------------------ converting
def convert(
    events: Iterable[dict],
    open_play_only: bool = True,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> dict[str, np.ndarray]:
    """Turn raw StatsBomb events into xT model columns.

    Keeps passes and carries (as ``move``) and shots. Coordinates are
    rescaled from StatsBomb's 120 x 80 to ``pitch_length x pitch_width``.
    With ``open_play_only`` set, set-piece passes, penalties and direct
    free-kick/corner shots are dropped.
    """
    sx, sy = pitch_length / SB_LENGTH, pitch_width / SB_WIDTH
    cols = {k: [] for k in ("type", "x", "y", "end_x", "end_y", "success", "goal")}

    def add(kind, loc, end, success, goal):
        cols["type"].append(kind)
        cols["x"].append(loc[0] * sx)
        cols["y"].append(loc[1] * sy)
        cols["end_x"].append(end[0] * sx if end else np.nan)
        cols["end_y"].append(end[1] * sy if end else np.nan)
        cols["success"].append(success)
        cols["goal"].append(goal)

    for ev in events:
        name = ev.get("type", {}).get("name")
        loc = ev.get("location")
        if not loc:
            continue

        if name == "Pass":
            p = ev["pass"]
            if open_play_only and p.get("type", {}).get("name") in SET_PIECE_PASS_TYPES:
                continue
            ok = "outcome" not in p
            add("move", loc, p["end_location"], float(ok), np.nan)

        elif name == "Carry":
            add("move", loc, ev["carry"]["end_location"], 1.0, np.nan)

        elif name == "Shot":
            s = ev["shot"]
            if open_play_only and s.get("type", {}).get("name") in SET_PIECE_SHOT_TYPES:
                continue
            scored = s.get("outcome", {}).get("name") == "Goal"
            add("shot", loc, None, np.nan, float(scored))

    return {
        k: np.asarray(v, dtype=object if k == "type" else float)
        for k, v in cols.items()
    }


def load_competition(
    competition_id: int,
    season_id: int,
    cache_dir: str | None = None,
    open_play_only: bool = True,
    max_matches: int | None = None,
    verbose: bool = False,
) -> dict[str, np.ndarray]:
    """Download (or read cached) matches for a season and convert them."""
    ids = match_ids(competition_id, season_id, cache_dir)[:max_matches]
    parts = []
    for i, mid in enumerate(ids, 1):
        if verbose:
            print(f"\r  match {i}/{len(ids)}", end="", flush=True)
        parts.append(convert(load_match_events(mid, cache_dir), open_play_only))
    if verbose:
        print()
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


# ------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    from .model import ExpectedThreat

    ap = argparse.ArgumentParser(description="Fit xT on StatsBomb open data.")
    ap.add_argument("--competition", type=int, help="competition_id (omit to list them)")
    ap.add_argument("--season", type=int, help="season_id")
    ap.add_argument("--cache-dir", default="statsbomb_cache", help="where to keep downloaded JSON")
    ap.add_argument("--max-matches", type=int, default=None)
    ap.add_argument("--include-set-pieces", action="store_true")
    ap.add_argument("--out", default="xt_grid.json")
    args = ap.parse_args(argv)

    if args.competition is None or args.season is None:
        for c in competitions(args.cache_dir):
            print(f"{c['competition_id']:>4} {c['season_id']:>4}  "
                  f"{c['competition_name']} {c['season_name']}")
        return

    events = load_competition(
        args.competition, args.season, args.cache_dir,
        open_play_only=not args.include_set_pieces,
        max_matches=args.max_matches, verbose=True,
    )
    n_shots = int((events["type"] == "shot").sum())
    print(f"{len(events['type'])} events, {n_shots} shots, "
          f"{int(np.nansum(events['goal']))} goals")

    model = ExpectedThreat().fit(events)
    print(model.to_text())
    model.save(args.out)
    print(f"Saved grid to {args.out}")


if __name__ == "__main__":
    main()
