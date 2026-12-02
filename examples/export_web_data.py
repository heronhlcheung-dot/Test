"""Fit xT on several StatsBomb groups and export data for the web explorer.

    python -m examples.export_web_data --cache-dir statsbomb_cache --out web/xt_data.json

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
from xt.statsbomb import PRESETS, load_competitions

DATASETS = [
    ("wc2022", "World Cup 2022", [(43, 106)], 3),
    ("intl-men", "Men's internationals", PRESETS["intl-men"], 4),
    ("intl-women", "Women's internationals", PRESETS["intl-women"], 4),
    ("big5-2015", "Top-five leagues 2015/16", PRESETS["big5-2015"], 10),
]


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


def export(cache_dir: str) -> dict:
    out = {"grid": {"l": 16, "w": 12, "pitch_length": 105, "pitch_width": 68},
           "datasets": []}
    for key, label, pairs, min_matches in DATASETS:
        print(f"{label}...")
        ev = load_competitions(pairs, cache_dir)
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
    ap.add_argument("--out", default="web/xt_data.json")
    args = ap.parse_args()
    data = export(args.cache_dir)
    with open(args.out, "w") as fh:
        json.dump(data, fh, separators=(",", ":"))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
