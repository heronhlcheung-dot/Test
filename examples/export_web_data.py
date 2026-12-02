"""Fit xG + xT on StatsBomb and Wyscout groups and export data for the web explorer.

    python -m examples.export_web_data --cache-dir statsbomb_cache \\
        --wyscout-cache-dir wyscout_cache --out-dir web/data

Writes ``index.json`` (every dataset's grids and summary, loaded first) and
one ``<key>.json`` per dataset (move transitions, player profiles and team
table), loaded when that dataset is opened.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from xt import ExpectedGoals, ExpectedThreat, statsbomb, wyscout
from xt.xg import log_loss

SB, WY = "StatsBomb", "Wyscout"
# key, label, source, loader args, minimum minutes for the player table
DATASETS = [
    ("wc2022", "World Cup 2022", SB, [(43, 106)], 270),
    ("intl-men", "Men's internationals", SB, statsbomb.PRESETS["intl-men"], 450),
    ("intl-women", "Women's internationals", SB, statsbomb.PRESETS["intl-women"], 450),
    ("big5-2015", "Top-five leagues 2015/16", SB, statsbomb.PRESETS["big5-2015"], 900),
    ("wy-intl", "World Cup 2018 + Euro 2016", WY, wyscout.PRESETS["intl"], 270),
    ("wy-big5-2017", "Top-five leagues 2017/18", WY, wyscout.PRESETS["big5-2017"], 900),
]
TOP = 30  # players kept per ranking; the page's list is the union


def load(source, args, cache_dir, wy_cache_dir):
    if source == SB:
        return statsbomb.load_competitions(args, cache_dir)
    return wyscout.load_competitions(args, wy_cache_dir)


def _r(a, d=4):
    return np.round(np.asarray(a, dtype=float), d).tolist()


def players(df: pd.DataFrame, min_minutes: float) -> list[dict]:
    mv = df[df.type == "move"]
    sh = df[df.type == "shot"]
    apps = df.dropna(subset=["player"]).drop_duplicates(["player", "match_id"])
    p = pd.DataFrame({
        "team": df.dropna(subset=["player"]).groupby("player").team.last(),
        "minutes": apps.groupby("player").minutes_played.sum(),
        "matches": apps.groupby("player").size(),
        "xt": mv.groupby("player").gained.sum(),
        "net": mv.groupby("player").net.sum(),
        "shots": sh.groupby("player").size(),
        "goals": sh.groupby("player").goal.sum(),
        "xg": sh.groupby("player").xg.sum(),
    }).fillna({"xt": 0, "net": 0, "shots": 0, "goals": 0, "xg": 0})
    p = p[p.minutes >= min_minutes].copy()
    p["xt90"] = p.xt / p.minutes * 90
    p["net90"] = p.net / p.minutes * 90
    p["gmx"] = p.goals - p.xg
    keep = set()
    for col in ("xt", "xt90", "net90", "gmx"):
        keep |= set(p.nlargest(TOP, col).index)
    p = p.loc[sorted(keep, key=lambda n: -p.xt[n])]

    out = []
    for name, r in p.iterrows():
        pm = mv[(mv.player == name) & (mv.success == 1)]
        zones = pm.groupby("zone").gained.sum()
        best = pm.nlargest(5, "gained")
        ps = sh[sh.player == name]
        out.append({
            "player": name, "team": r.team,
            "minutes": int(round(r.minutes)), "matches": int(r.matches),
            "xt": round(r.xt, 3), "xt90": round(r.xt90, 4),
            "net": round(r.net, 3), "net90": round(r.net90, 4),
            "shots": int(r.shots), "goals": int(r.goals), "xg": round(r.xg, 2),
            "gmx": round(r.gmx, 2),
            "zones": [[int(z), round(float(v), 4)] for z, v in zones.items() if abs(v) >= 5e-4],
            "best": [[round(a, 1), round(b, 1), round(c, 1), round(d, 1), round(g, 3)]
                     for a, b, c, d, g in best[["x", "y", "end_x", "end_y", "gained"]].itertuples(index=False)],
            "shotmap": [[round(a, 1), round(b, 1), round(x, 3), int(g)]
                        for a, b, x, g in ps[["x", "y", "xg", "goal"]].itertuples(index=False)],
        })
    return out


def teams(df: pd.DataFrame) -> list[dict]:
    df = df.dropna(subset=["team"])
    mt = pd.DataFrame({
        "xt": df[df.type == "move"].groupby(["match_id", "team"]).gained.sum(),
        "xg": df[df.type == "shot"].groupby(["match_id", "team"]).xg.sum(),
        "goals": df[df.type == "shot"].groupby(["match_id", "team"]).goal.sum(),
    }).fillna(0).reset_index()
    both = mt.merge(mt, on="match_id", suffixes=("", "_opp"))
    both = both[both.team != both.team_opp]
    g = both.groupby("team")
    t = pd.DataFrame({
        "matches": g.size(),
        "xt_for": g.xt.sum(), "xt_against": g.xt_opp.sum(),
        "xg_for": g.xg.sum(), "xg_against": g.xg_opp.sum(),
        "goals_for": g.goals.sum(), "goals_against": g.goals_opp.sum(),
    })
    t = t[t.matches >= 3]
    return [
        {"team": name, "matches": int(r.matches),
         **{k: round(float(r[k]) / r.matches, 3) for k in
            ("xt_for", "xt_against", "xg_for", "xg_against", "goals_for", "goals_against")}}
        for name, r in t.sort_values("xt_for", ascending=False).iterrows()
    ]


def export(cache_dir: str, wy_cache_dir: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    index = {"grid": {"l": 16, "w": 12, "pitch_length": 105, "pitch_width": 68},
             "datasets": []}
    for key, label, source, args, min_minutes in DATASETS:
        print(f"{source}: {label}...")
        ev = load(source, args, cache_dir, wy_cache_dir)
        xgm = ExpectedGoals().fit(ev)
        ev["xg"] = xgm.predict_events(ev)
        model = ExpectedThreat().fit(ev, goal_column="xg")
        df = pd.DataFrame({k: v for k, v in ev.items()})
        df["gained"] = model.rate(ev)
        df["net"] = model.rate(ev, penalise_failures=True)
        df["zone"] = model.flat_index(df.x, df.y)

        s = df.type == "shot"
        check = {"ll_ours": round(log_loss(df.xg[s], df.goal[s]), 4),
                 "ll_base": round(log_loss(np.full(s.sum(), df.goal[s].mean()), df.goal[s]), 4)}
        prov = df.provider_xg[s]
        if prov.notna().mean() > 0.9:
            ok = prov.notna()
            check["corr"] = round(float(np.corrcoef(df.xg[s][ok], prov[ok])[0, 1]), 3)
            check["ll_provider"] = round(log_loss(prov[ok], df.goal[s][ok]), 4)

        T = model.transition
        detail = {
            "trans": [[[int(j), round(float(T[i, j]), 4)] for j in np.nonzero(T[i] >= 0.002)[0]]
                      for i in range(model.n_zones)],
            "players": players(df, min_minutes),
            "teams": teams(df),
        }
        with open(os.path.join(out_dir, f"{key}.json"), "w") as fh:
            json.dump(detail, fh, separators=(",", ":"))

        index["datasets"].append({
            "key": key, "label": label, "source": source,
            "minutes": "line-ups" if source == SB else "estimated",
            "min_minutes": min_minutes,
            "matches": int(df.match_id.nunique()), "events": int(len(df)),
            "shots": int(s.sum()), "goals": int(df.goal[s].sum()),
            "xg": round(float(df.xg[s].sum()), 1), "xg_check": check,
            "xt": _r(model.xt, 5), "shot": _r(model.shot_prob),
            "move": _r(model.move_prob), "goal": _r(model.goal_prob),
        })
    with open(os.path.join(out_dir, "index.json"), "w") as fh:
        json.dump(index, fh, separators=(",", ":"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="statsbomb_cache")
    ap.add_argument("--wyscout-cache-dir", default="wyscout_cache")
    ap.add_argument("--out-dir", default="web/data")
    args = ap.parse_args()
    export(args.cache_dir, args.wyscout_cache_dir, args.out_dir)
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
