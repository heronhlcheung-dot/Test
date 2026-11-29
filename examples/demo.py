"""Fit xT on synthetic events, print the grid and the most threatening moves.

Run from the repo root:  python -m examples.demo
"""

import numpy as np

from xt import ExpectedThreat, generate_events


def main() -> None:
    events = generate_events(n_possessions=30000, seed=42)
    n_shots = int((events["type"] == "shot").sum())
    print(f"{len(events['type'])} events, {n_shots} shots, "
          f"{int(np.nansum(events['goal']))} goals\n")

    model = ExpectedThreat(l=16, w=12).fit(events, method="iterate")
    print(f"Converged in {len(model.heatmaps) - 1} iterations\n")
    print("xT grid (attacking left -> right):")
    print(model.to_text(decimals=3))

    gained = model.rate(events)
    top = np.argsort(np.nan_to_num(gained, nan=-np.inf))[::-1][:5]
    print("\nTop 5 moves by xT added:")
    for i in top:
        print(f"  ({events['x'][i]:5.1f},{events['y'][i]:5.1f}) -> "
              f"({events['end_x'][i]:5.1f},{events['end_y'][i]:5.1f})  "
              f"xT +{gained[i]:.3f}")

    model.save("xt_grid.json")
    print("\nSaved grid to xt_grid.json")


if __name__ == "__main__":
    main()
