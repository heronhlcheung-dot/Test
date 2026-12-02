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

Combine tournaments with ``--add COMP:SEASON`` or a ``--preset``:

    python -m xt.statsbomb --preset intl-men --add 72:107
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
COLUMNS = ("type", "x", "y", "end_x", "end_y", "success", "goal", "player", "team",
           "match_id", "header", "provider_xg")


# Ready-made groups of (competition_id, season_id). Only complete tournaments
# and seasons are included: several open-data seasons cover one club only
# (e.g. La Liga 2004-2021 is Barcelona matches), which would bias the grid.
PRESETS: dict[str, list[tuple[int, int]]] = {
    "intl-men": [
        (43, 3), (43, 106),        # World Cup 2018, 2022
        (55, 43), (55, 282),       # Euro 2020, 2024
        (223, 282),                # Copa America 2024
        (1267, 107),               # Africa Cup of Nations 2023
    ],
    "intl-women": [
        (72, 30), (72, 107),       # Women's World Cup 2019, 2023
        (53, 106), (53, 315),      # Women's Euro 2022, 2025
    ],
    "big5-2015": [
        (2, 27), (11, 27), (9, 27), (12, 27), (7, 27),  # 2015/16 top-five leagues
    ],
}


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
    match_id: int | None = None,
) -> dict[str, np.ndarray]:
    """Turn raw StatsBomb events into xT model columns.

    Besides the model columns this keeps ``player``, ``team``, ``match_id``,
    ``minutes_played`` (that player's minutes in the match), ``header`` and
    ``provider_xg`` (StatsBomb's own xG, for checking ours). ``fit`` ignores them.

    Keeps passes and carries (as ``move``) and shots. Coordinates are
    rescaled from StatsBomb's 120 x 80 to ``pitch_length x pitch_width``.
    With ``open_play_only`` set, set-piece passes, penalties and direct
    free-kick/corner shots are dropped.
    """
    sx, sy = pitch_length / SB_LENGTH, pitch_width / SB_WIDTH
    events = list(events)
    cols = {k: [] for k in COLUMNS}
    ev_meta = {}

    def add(kind, loc, end, success, goal, header=np.nan, provider_xg=np.nan):
        cols["header"].append(header)
        cols["provider_xg"].append(provider_xg)
        cols["player"].append(ev_meta.get("player"))
        cols["team"].append(ev_meta.get("team"))
        cols["match_id"].append(ev_meta.get("match_id"))
        cols["type"].append(kind)
        cols["x"].append(loc[0] * sx)
        cols["y"].append(loc[1] * sy)
        cols["end_x"].append(end[0] * sx if end else np.nan)
        cols["end_y"].append(end[1] * sy if end else np.nan)
        cols["success"].append(success)
        cols["goal"].append(goal)

    for ev in events:
        ev_meta["player"] = ev.get("player", {}).get("name")
        ev_meta["team"] = ev.get("team", {}).get("name")
        ev_meta["match_id"] = match_id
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
            head = float(s.get("body_part", {}).get("name") == "Head")
            add("shot", loc, None, np.nan, float(scored), head,
                float(s.get("statsbomb_xg", np.nan)))

    mins = player_minutes(events)
    cols["minutes_played"] = [mins.get(p, np.nan) for p in cols["player"]]

    return {
        k: np.asarray(v, dtype=object if k in ("type", "player", "team") else float)
        for k, v in cols.items()
    }


def player_minutes(events: list[dict]) -> dict[str, float]:
    """Minutes each player was on the pitch, from the line-ups, substitutions
    and red cards. StatsBomb's ``minute`` runs on across periods."""
    clock = lambda e: e.get("minute", 0) + e.get("second", 0) / 60
    end = max((clock(e) for e in events), default=0.0)
    on, off = {}, {}
    for e in events:
        name = e.get("type", {}).get("name")
        if name == "Starting XI":
            for p in e.get("tactics", {}).get("lineup", []):
                on[p["player"]["name"]] = 0.0
        elif name == "Substitution":
            off[e["player"]["name"]] = clock(e)
            on[e["substitution"]["replacement"]["name"]] = clock(e)
        else:
            card = ((e.get("foul_committed") or {}).get("card") or
                    (e.get("bad_behaviour") or {}).get("card") or {}).get("name")
            if card in ("Red Card", "Second Yellow") and "player" in e:
                off[e["player"]["name"]] = clock(e)
    return {p: max(0.0, off.get(p, end) - t0) for p, t0 in on.items()}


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
        parts.append(convert(load_match_events(mid, cache_dir), open_play_only, match_id=mid))
    if verbose:
        print()
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def load_competitions(
    pairs: Iterable[tuple[int, int]],
    cache_dir: str | None = None,
    open_play_only: bool = True,
    max_matches: int | None = None,
    verbose: bool = False,
) -> dict[str, np.ndarray]:
    """Load and combine several (competition_id, season_id) pairs."""
    parts = []
    for comp, season in pairs:
        if verbose:
            print(f"competition {comp}, season {season}")
        parts.append(load_competition(comp, season, cache_dir, open_play_only,
                                      max_matches, verbose))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _parse_pair(text: str) -> tuple[int, int]:
    comp, _, season = text.partition(":")
    try:
        return int(comp), int(season)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected COMPETITION:SEASON, got {text!r}")


# ------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    from .model import ExpectedThreat

    ap = argparse.ArgumentParser(description="Fit xT on StatsBomb open data.")
    ap.add_argument("--competition", type=int, help="competition_id (omit everything to list them)")
    ap.add_argument("--season", type=int, help="season_id")
    ap.add_argument("--add", type=_parse_pair, action="append", default=[], metavar="COMP:SEASON",
                    help="extra competition:season to include (repeatable), e.g. --add 55:282")
    ap.add_argument("--preset", action="append", default=[], choices=sorted(PRESETS),
                    help="ready-made group of tournaments (repeatable)")
    ap.add_argument("--cache-dir", default="statsbomb_cache", help="where to keep downloaded JSON")
    ap.add_argument("--max-matches", type=int, default=None)
    ap.add_argument("--include-set-pieces", action="store_true")
    ap.add_argument("--out", default="xt_grid.json")
    args = ap.parse_args(argv)

    pairs = list(args.add)
    for name in args.preset:
        pairs += PRESETS[name]
    if args.competition is not None and args.season is not None:
        pairs.insert(0, (args.competition, args.season))
    elif args.competition is not None or args.season is not None:
        ap.error("--competition and --season must be given together")
    pairs = list(dict.fromkeys(pairs))

    if not pairs:
        for c in competitions(args.cache_dir):
            print(f"{c['competition_id']:>4} {c['season_id']:>4}  "
                  f"{c['competition_name']} {c['season_name']}")
        print("\npresets: " + ", ".join(sorted(PRESETS)))
        return

    events = load_competitions(
        pairs, args.cache_dir,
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
