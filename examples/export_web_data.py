"""Fit xT on StatsBomb and Wyscout groups and export data for the web explorer.

    python -m examples.export_web_data --cache-dir statsbomb_cache \\
        --wyscout-cache-dir wyscout_cache --out web/xt_data.json

Writes one JSON object with, per dataset: the xT grid, the shot / move /
goal probabilities, where successful moves from each zone go (sparse), and
the players who added the most xT with open-play passes and carries.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from xt import ExpectedThreat
from xt import statsbomb, wyscout

SB, WY = "StatsBomb", "Wyscout"
# key, label, source, loader args, min matches for the player table
DATASETS = [
    ("wc2022", "World Cup 2022", SB, [(43, 106)], 3),
    ("intl-men", "Men's internationals", SB, statsbomb.PRESETS["intl-men"], 4),
    ("intl-women", "Women's internationals", SB, statsbomb.PRESETS["intl-women"], 4),
    ("big5-2015", "Top-five leagues 2015/16", SB, statsbomb.PRESETS["big5-2015"], 10),
    ("wy-intl", "World Cup 2018 + Euro 2016", WY, wyscout.PRESETS["intl"], 3),
    ("wy-big5-2017", "Top-five leagues 2017/18", WY, wyscout.PRESETS["big5-2017"], 10),
]


def load(source, args, cache_dir, wy_cache_dir):
    if source == SB:
        return statsbomb.load_competitions(args, cache_dir)
    return wyscout.load_competitions(args, wy_cache_dir)


def _r(a, d=4):
    return np.round(np.asarray(a, dtype=float), d).tolist()


def players_table(events, gained, min_matches, top=40):
    tot = defaultdict(float)
    moves = defaultdict(int)
    matches = defaultdict(set)
    team_of = {}
    ok = ~np.isnan(gained)
    for p, t, mid, g in zip(events["player"][ok], events["team"][ok],
                            events["match_id"][ok], gained[ok]):
        if p is None:
            continue
        tot[p] += g
        moves[p] += 1
        matches[p].add(mid)
        team_of[p] = t
    rows = [
        {"player": p, "team": team_of[p], "xt": round(tot[p], 3),
         "matches": len(matches[p]), "moves": moves[p],
         "per_match": round(tot[p] / len(matches[p]), 4)}
        for p in tot if len(matches[p]) >= min_matches
    ]
    rows.sort(key=lambda r: r["xt"], reverse=True)
    return rows[:top]


def export(cache_dir: str, wy_cache_dir: str) -> dict:
    out = {"grid": {"l": 16, "w": 12, "pitch_length": 105, "pitch_width": 68},
           "datasets": []}
    for key, label, source, args, min_matches in DATASETS:
        print(f"{source}: {label}...")
        ev = load(source, args, cache_dir, wy_cache_dir)
        model = ExpectedThreat().fit(ev)
        gained = model.rate(ev)
        T = model.transition
        trans = [
            [[int(j), round(float(T[i, j]), 4)] for j in np.nonzero(T[i] >= 0.002)[0]]
            for i in range(model.n_zones)
        ]
        is_shot = ev["type"] == "shot"
        out["datasets"].append({
            "key": key,
            "label": label,
            "source": source,
            "matches": int(len(set(ev["match_id"].tolist()))),
            "events": int(len(ev["type"])),
            "shots": int(is_shot.sum()),
            "goals": int(np.nansum(ev["goal"])),
            "xt": _r(model.xt, 5),
            "shot": _r(model.shot_prob),
            "move": _r(model.move_prob),
            "goal": _r(model.goal_prob),
            "trans": trans,
            "players": players_table(ev, gained, min_matches),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="statsbomb_cache")
    ap.add_argument("--wyscout-cache-dir", default="wyscout_cache")
    ap.add_argument("--out", default="web/xt_data.json")
    args = ap.parse_args()
    data = export(args.cache_dir, args.wyscout_cache_dir)
    with open(args.out, "w") as fh:
        json.dump(data, fh, separators=(",", ":"))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
