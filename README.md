# Expected Threat (xT)

A NumPy implementation of **Expected Threat**, the possession-value model introduced by Karun Singh (2018).
It works out how likely a team is to score from each area of the pitch, so you can rate every pass and carry by
how much it raised that chance.

## The model

The pitch is split into an `L x W` grid (16 x 12 by default). For a player on the ball in zone `z`:

```
xT(z) = s(z)·g(z)  +  m(z)·Σ_z' T(z→z')·xT(z')
```

| term | meaning |
|---|---|
| `s(z)` / `m(z)` | how often a player in `z` shoots or moves the ball (pass/carry) |
| `g(z)` | chance a shot from `z` is scored (smoothed toward the league average with a Beta prior) |
| `T(z→z')` | chance a move from `z` ends in `z'` with the team still in possession; failed moves lose the ball and are worth 0 |

You can solve this with Singh's value iteration (`method="iterate"`, which keeps the surface from every step in
`model.heatmaps`) or exactly as the linear system `(I − diag(m)·T)·xT = s·g` (`method="solve"`, the default).

## Usage

```python
from xt import ExpectedThreat

# events: dict of arrays or pandas DataFrame, attacking left -> right
# columns: type ('move'|'shot'), x, y, end_x, end_y, success, goal
model = ExpectedThreat(l=16, w=12, pitch_length=105, pitch_width=68).fit(events)

model.xt                                   # (12, 16) grid
model.value(x, y)                          # xT of a location
model.rate(events)                         # xT added per move = xT(end) − xT(start)
model.rate(events, penalise_failures=True, interpolate=True)
model.save("xt_grid.json"); ExpectedThreat.load("xt_grid.json")
```

Convert real data (StatsBomb, Wyscout, Opta) into this shape first. Passes, carries and dribbles count as `move`.
Flip coordinates so every team attacks toward `x = pitch_length`.

## StatsBomb open data

`xt/statsbomb.py` downloads [StatsBomb open data](https://github.com/statsbomb/open-data) and converts it
(credit StatsBomb if you publish results made from it):

```bash
python -m xt.statsbomb                                   # list competition/season ids
python -m xt.statsbomb --competition 43 --season 106     # fit on World Cup 2022
python -m xt.statsbomb --preset intl-men --add 72:107     # combine tournaments
```

Any `COMPETITION:SEASON` from the listing can be added with `--add`. Ready-made groups (`--preset`, repeatable):

| preset | contents |
|---|---|
| `intl-men` | World Cup 2018, 2022 · Euro 2020, 2024 · Copa América 2024 · AFCON 2023 |
| `intl-women` | Women's World Cup 2019, 2023 · Women's Euro 2022, 2025 |
| `big5-2015` | 2015/16 Premier League, La Liga, Bundesliga, Serie A, Ligue 1 (full seasons) |

Some open-data seasons only cover one club's matches (La Liga 2004–2021 is Barcelona games, Premier League
2003/04 is Arsenal's, and most pre-2000 entries are a handful of finals). Mixing these in skews the grid toward
that team, so the presets leave them out.

```python
from xt import ExpectedThreat
from xt.statsbomb import load_competition, load_match_events, convert

events = load_competition(43, 106, cache_dir="statsbomb_cache")   # whole season
# or: load_competitions([(43, 106), (55, 282)], cache_dir="statsbomb_cache")
model = ExpectedThreat().fit(events)

match = convert(load_match_events(3869685))                      # rate one match's moves
match["xt_added"] = model.rate(match)
```

What the converter does:
- **Passes and carries** become `move`, and **shots** become `shot`. A pass counts as successful when StatsBomb
  gives it no `outcome`. Carries always count as successful.
- **Coordinates** are rescaled from StatsBomb's 120×80 pitch to 105×68. StatsBomb already records every event
  with the acting team attacking left to right, so nothing needs flipping.
- **Open play only** by default: corners, free kicks, throw-ins, goal kicks, kick-offs and penalties are left
  out. Pass `open_play_only=False` (or `--include-set-pieces`) to keep them.

## Wyscout public dataset

`xt/wyscout.py` reads the [Wyscout public dataset](https://doi.org/10.6084/m9.figshare.c.4415000)
(Pappalardo et al., *Scientific Data* 6, 236, 2019, CC BY 4.0): 1,941 matches from the 2017/18 top-five leagues,
World Cup 2018 and Euro 2016. It downloads match by match from a
[GitHub mirror](https://github.com/koenvo/wyscout-soccer-match-event-dataset) and caches the converted events
(about 15 MB for all of it).

```bash
python -m xt.wyscout                                      # list competitions and presets
python -m xt.wyscout --preset big5-2017 --preset intl     # fit on everything
```

Wyscout coordinates run 0–100 and already face the attacking direction. Passes tagged accurate (1801) count as
successful. Wyscout records **no carries**, only "accelerations" (runs with the ball), which count as moves. With
fewer recorded steps per possession, midfield zones come out about 1.5× higher than in a StatsBomb fit, so compare
grids within one provider.

## Expected goals (xG)

`xt/xg.py` is a small logistic-regression xG model (goal-mouth angle, distance, log distance, header). Feed it
into xT so each zone's scoring chance comes from shot quality instead of raw goal counts:

```python
from xt import ExpectedGoals, ExpectedThreat
events["xg"] = ExpectedGoals().fit(events).predict_events(events)
model = ExpectedThreat().fit(events, goal_column="xg")
```

On World Cup 2022 it agrees with StatsBomb's own xG at r = 0.83. Its log loss is 0.289, against 0.270 for
StatsBomb's model (which also uses defender positions) and 0.343 for a flat average.

## Minutes, per 90 and net xT

Both converters add `minutes_played` (that player's minutes in the match):
- **StatsBomb:** from line-ups, substitutions and red cards.
- **Wyscout:** the public files have no line-ups, so minutes are estimated from first and last touch. A first touch
  within 15 minutes counts as starting; a last touch within the final 10 counts as finishing.

`model.rate(events, penalise_failures=True)` gives **net xT**, which charges a player the threat they held when they
lost the ball.

## Interactive explorer

`web/index.html` shows the xT grid on a pitch:
- **Pitch:** pick zones to price a move, switch layers (threat, shot chance, xG per shot, move chance), or compare
  any two datasets as a difference map.
- **Players:** rank by xT added, per 90, net per 90 or goals minus xG, and open a player's own map of where they
  add threat, their biggest moves and their shots.
- **Teams:** xT and xG created and conceded per match.

Rebuild its data (`web/data/index.json` plus one file per dataset) with:

```bash
python -m examples.export_web_data --cache-dir statsbomb_cache --wyscout-cache-dir wyscout_cache --out-dir web/data
cd web && python -m http.server   # then open http://localhost:8000
```

## Demo and tests

```bash
python -m examples.demo   # fits on synthetic events, prints grid + top moves
python -m pytest -q
```

`xt/synthetic.py` makes rough synthetic possessions so the code runs without a data licence. Fit on real data
before reading anything into the values.
