"""Convert the Wyscout public dataset into ``ExpectedThreat.fit`` events.

Data: Pappalardo et al., "A public data set of spatio-temporal match events
in soccer competitions", Scientific Data 6, 236 (2019), CC BY 4.0. Credit it
if you publish anything made from it. The original is on figshare; this
module reads the per-match copy at github.com/koenvo/wyscout-soccer-match-event-dataset
because each match can be fetched on its own.

Wyscout details that matter here:

* Coordinates run 0-100 on both axes and every event is already from the
  acting team's point of view, attacking towards ``x = 100``.
* A pass is complete when it carries tag 1801 ("accurate").
* Shots carry tag 101 when scored.
* Shots tagged 403 are headers (or other body parts).
* The per-match files have no line-ups, so minutes played are estimated
  from each player's first and last event (see ``estimate_minutes``).
* There are no carries. The nearest thing is "Acceleration" (a player
  running with the ball), which we count as a move. With fewer recorded
  actions per possession, the ball reaches the box in fewer steps, so a
  Wyscout fit gives midfield zones roughly 1.5x the xT of a StatsBomb fit.
  Compare grids within one provider, not across them.

Usage:

    python -m xt.wyscout --preset big5-2017 --out xt_wyscout.json
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

import numpy as np

BASE_URL = ("https://raw.githubusercontent.com/koenvo/"
            "wyscout-soccer-match-event-dataset/main/processed")

# key -> (source file name in the index, label)
COMPETITIONS = {
    "premier-league-2017": ("England", "Premier League 2017/18"),
    "la-liga-2017": ("Spain", "La Liga 2017/18"),
    "bundesliga-2017": ("Germany", "Bundesliga 2017/18"),
    "serie-a-2017": ("Italy", "Serie A 2017/18"),
    "ligue-1-2017": ("France", "Ligue 1 2017/18"),
    "world-cup-2018": ("World_Cup", "World Cup 2018"),
    "euro-2016": ("European_Championship", "Euro 2016"),
}
PRESETS = {
    "big5-2017": ["premier-league-2017", "la-liga-2017", "bundesliga-2017",
                  "serie-a-2017", "ligue-1-2017"],
    "intl": ["world-cup-2018", "euro-2016"],
}

ACCURATE, NOT_ACCURATE, GOAL = 1801, 1802, 101
SET_PIECE_SHOTS = {"Free kick shot", "Penalty"}
HEAD_OR_BODY = 403
COLUMNS = ("type", "x", "y", "end_x", "end_y", "success", "goal", "player", "team",
           "match_id", "header", "provider_xg", "minutes_played")
CACHE_VERSION = 3
PERIOD_START = {"1H": 0.0, "2H": 45.0, "E1": 90.0, "E2": 105.0}
_UESC = re.compile(r"\\u([0-9a-fA-F]{4})")


def _fix(text):
    """The mirror stores some names with literal \\uXXXX escapes."""
    return _UESC.sub(lambda m: chr(int(m.group(1), 16)), text) if text else text


def _fetch(url: str, retries: int = 4) -> bytes:
    """GET with retries: large files are sometimes cut off mid-transfer."""
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                return resp.read()
        except (OSError, http.client.HTTPException):
            if attempt == retries:
                raise
            time.sleep(2 ** attempt)


# --------------------------------------------------------------- loading
def match_index(cache_dir: str | None = None) -> dict[str, list[int]]:
    """Match ids per index source name (``England``, ``World_Cup``...)."""
    local = os.path.join(cache_dir, "wyscout", "index.md") if cache_dir else None
    if local and os.path.exists(local):
        with open(local, encoding="utf-8") as fh:
            text = fh.read()
    else:
        text = _fetch(f"{BASE_URL}/README.md").decode("utf-8")
        if local:
            os.makedirs(os.path.dirname(local), exist_ok=True)
            with open(local, "w", encoding="utf-8") as fh:
                fh.write(text)
    out: dict[str, list[int]] = {}
    for mid, src in re.findall(r"^\|\[(\d+)\].*\|matches_(\w+)\.json\|\s*$", text, re.M):
        out.setdefault(src, []).append(int(mid))
    return out


def load_match(match_id: int) -> dict:
    """Raw Wyscout match: ``{"events": [...], "teams": {...}, "players": {...}}``."""
    return json.loads(_fetch(f"{BASE_URL}/files/{match_id}.json"))


# ------------------------------------------------------------ converting
def convert(
    match: dict,
    open_play_only: bool = True,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> dict[str, np.ndarray]:
    """Turn one raw Wyscout match into xT model columns."""
    sx, sy = pitch_length / 100.0, pitch_width / 100.0
    teams = {str(k): " ".join(_fix((v or {}).get("name") or "").split()) or None for k, v in (match.get("teams") or {}).items()}
    players = {}
    for plist in (match.get("players") or {}).values():
        for p in plist or []:
            if not p:
                continue
            info = p.get("player") or {}
            name = " ".join(x for x in (info.get("firstName"), info.get("lastName")) if x)
            players[p.get("playerId")] = " ".join(_fix(name).split()) or None
    cols = {k: [] for k in COLUMNS if k != "minutes_played"}
    pids = []

    def add(ev, kind, end, success, goal, header=np.nan):
        start = ev["positions"][0]
        cols["header"].append(header)
        cols["provider_xg"].append(np.nan)
        cols["type"].append(kind)
        cols["x"].append(start["x"] * sx)
        cols["y"].append(start["y"] * sy)
        cols["end_x"].append(end["x"] * sx if end else np.nan)
        cols["end_y"].append(end["y"] * sy if end else np.nan)
        cols["success"].append(success)
        cols["goal"].append(goal)
        cols["player"].append(players.get(ev.get("playerId")))
        pids.append(ev.get("playerId"))
        cols["team"].append(teams.get(str(ev.get("teamId"))))
        cols["match_id"].append(ev.get("matchId"))

    for ev in match["events"]:
        pos = ev.get("positions") or []
        if not pos:
            continue
        name, sub = ev.get("eventName"), ev.get("subEventName")
        tags = {t["id"] for t in ev.get("tags", [])}
        end = pos[1] if len(pos) > 1 else None

        if name == "Pass" and end:
            add(ev, "move", end, float(ACCURATE in tags), np.nan)
        elif sub == "Acceleration" and end:
            add(ev, "move", end, float(NOT_ACCURATE not in tags), np.nan)
        elif name == "Shot":
            add(ev, "shot", None, np.nan, float(GOAL in tags), float(HEAD_OR_BODY in tags))
        elif name == "Free Kick" and not open_play_only:
            if sub in SET_PIECE_SHOTS:
                add(ev, "shot", None, np.nan, float(GOAL in tags), float(HEAD_OR_BODY in tags))
            elif end:
                add(ev, "move", end, float(ACCURATE in tags), np.nan)

    mins = estimate_minutes(match["events"])
    cols["minutes_played"] = [mins.get(pid, np.nan) for pid in pids]
    return {
        k: np.asarray(v, dtype=object if k in ("type", "player", "team") else float)
        for k, v in cols.items()
    }


def estimate_minutes(events: list[dict]) -> dict[int, float]:
    """Minutes on the pitch per player id, estimated from first and last touch.

    The public dataset has no line-ups or substitutions per match, so a
    player whose first event comes in the first 15 minutes is taken to have
    started, and one whose last event is in the final 10 to have finished.
    """
    t = {}
    for ev in events:
        pid = ev.get("playerId")
        if not pid or ev.get("matchPeriod") not in PERIOD_START:
            continue
        m = PERIOD_START[ev["matchPeriod"]] + ev.get("eventSec", 0) / 60
        lo, hi = t.get(pid, (m, m))
        t[pid] = (min(lo, m), max(hi, m))
    if not t:
        return {}
    end = max(max(hi for _, hi in t.values()), 90.0)
    out = {}
    for pid, (lo, hi) in t.items():
        start = 0.0 if lo < 15 else lo
        stop = end if hi > end - 10 else hi
        out[pid] = max(stop - start, 1.0)
    return out


def _concat(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in COLUMNS}


def load_competition(
    key: str,
    cache_dir: str | None = None,
    open_play_only: bool = True,
    workers: int = 4,
    verbose: bool = False,
) -> dict[str, np.ndarray]:
    """Download and convert one competition from ``COMPETITIONS``.

    With a ``cache_dir``, the converted events (not the ~0.5 MB raw files)
    are saved as one ``.npz`` per competition, so a second load is instant.
    """
    src, label = COMPETITIONS[key]
    cache = None
    if cache_dir:
        tag = "open" if open_play_only else "all"
        cache = os.path.join(cache_dir, "wyscout", f"{key}-{tag}-v{CACHE_VERSION}.npz")
        if os.path.exists(cache):
            with np.load(cache, allow_pickle=True) as z:
                return {k: z[k] for k in COLUMNS}

    ids = match_index(cache_dir)[src]
    done = 0

    def one(mid):
        return convert(load_match(mid), open_play_only)

    parts = []
    with ThreadPoolExecutor(workers) as pool:
        for part in pool.map(one, ids):
            parts.append(part)
            done += 1
            if verbose:
                print(f"\r  {label}: match {done}/{len(ids)}", end="", flush=True)
    if verbose:
        print()
    events = _concat(parts)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(cache, **events)
    return events


def load_competitions(keys: Iterable[str], cache_dir: str | None = None,
                      open_play_only: bool = True, verbose: bool = False):
    return _concat([load_competition(k, cache_dir, open_play_only, verbose=verbose)
                    for k in keys])


# ------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    from .model import ExpectedThreat

    ap = argparse.ArgumentParser(description="Fit xT on the Wyscout public dataset.")
    ap.add_argument("--competition", action="append", default=[], choices=sorted(COMPETITIONS))
    ap.add_argument("--preset", action="append", default=[], choices=sorted(PRESETS))
    ap.add_argument("--cache-dir", default="wyscout_cache")
    ap.add_argument("--include-set-pieces", action="store_true")
    ap.add_argument("--out", default="xt_grid.json")
    args = ap.parse_args(argv)

    keys = list(args.competition)
    for p in args.preset:
        keys += PRESETS[p]
    keys = list(dict.fromkeys(keys))
    if not keys:
        for k, (_, label) in COMPETITIONS.items():
            print(f"{k:<22} {label}")
        print("\npresets: " + ", ".join(f"{k} ({', '.join(v)})" for k, v in PRESETS.items()))
        return

    events = load_competitions(keys, args.cache_dir,
                               not args.include_set_pieces, verbose=True)
    n_shots = int((events["type"] == "shot").sum())
    print(f"{len(events['type'])} events, {n_shots} shots, "
          f"{int(np.nansum(events['goal']))} goals")
    model = ExpectedThreat().fit(events)
    print(model.to_text())
    model.save(args.out)
    print(f"Saved grid to {args.out}")


if __name__ == "__main__":
    main()
