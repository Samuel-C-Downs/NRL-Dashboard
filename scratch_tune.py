"""Scratch: tune the Elo parameters against held-out seasons.

    python scratch_tune.py
    python scratch_tune.py --holdout-from 2015
    python scratch_tune.py --home 40,60,80,100 --k 10,15,20,25

Method, and why it matters:

Elo ratings carry forward, so a parameter set cannot be fitted on one slice
of history and applied to another -- every run has to walk all 15,000
matches from 1908. What *can* be held out is the scoring. Each run is
scored only on recent seasons, with the earlier century acting as burn-in.
Picking parameters on the same matches you then quote the score for is how
you end up reporting a number the model cannot repeat.

Two metrics, answering different questions:

  brier  how good the predictions are overall (0.25 = coin flip)
  bias   whether they are systematically off in one direction. Positive
         means home sides win more often than predicted, which points at
         home_advantage rather than at noise.

A low Brier with a large bias means the model ranks clubs well but has the
home-ground constant wrong.

Both metrics are validated by construction: tests/test_transform_elo.py
simulates seasons with a known home advantage planted in them and confirms
this search lands on it. On balanced synthetic fixtures the recovery is
exact, and bias falls to roughly zero at the true value -- so bias really is
a residual worth driving down, at about 0.0013 per point of home_advantage.

That check is only trustworthy because the synthetic fixtures give each pair
one match at each ground. An earlier version had the stronger club at home
every time, which credited strength to home advantage and recovered a value
far too high. Real fixtures are nearly balanced in the modern era, less so
early on.

One known source of noise this does not model: finals are played at neutral
grounds, but one side is still recorded as home, so roughly 2% of matches
have a home advantage that does not exist. Adding an is_neutral_venue flag
to the mart and zeroing the adjustment for those matches would tighten this.
"""

from __future__ import annotations

import argparse
import itertools
import time

import pandas as pd

from nrl.config import SILVER_DIR
from nrl.transform import ClubResolver, EloConfig, EloModel
from nrl.transform.elo import calibration, evaluate

# Scored windows. Pre-1930 is burn-in: clubs are still being seeded and
# almost every rating sits near its starting value.
BURN_IN_UNTIL = 1930


def parse_floats(text: str) -> list[float]:
    return [float(v) for v in text.split(",") if v.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", default="40,50,60,70,80",
                    help="home_advantage values to try")
    ap.add_argument("--k", default="12,16,20,24",
                    help="k_factor values to try")
    ap.add_argument("--dampener", default="2.2",
                    help="mov_dampener values to try")
    ap.add_argument("--regression", default="0.25",
                    help="season_regression values to try")
    ap.add_argument("--holdout-from", type=int, default=2011,
                    help="first season to score; earlier ones are burn-in")
    ap.add_argument("--mode", default="fixed",
                    help="comma-separated: fixed, rolling, or both")
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    fct = pd.read_parquet(SILVER_DIR / "fct_match.parquet")
    resolver = ClubResolver.load()
    played = int(fct["result_type"].eq("played").sum())

    modes = [m.strip() for m in args.mode.split(",") if m.strip()]
    grid = list(itertools.product(
        parse_floats(args.home),
        parse_floats(args.k),
        parse_floats(args.dampener),
        parse_floats(args.regression),
        modes,
    ))

    print(f"{played:,} played matches, {fct['season'].nunique()} seasons")
    print(f"scoring on {args.holdout_from}+ ; "
          f"burn-in excluded before {BURN_IN_UNTIL}")
    print(f"{len(grid)} parameter combinations\n")

    rows = []
    started = time.monotonic()

    for i, (home, k, damp, regr, mode) in enumerate(grid, 1):
        cfg = EloConfig(home_advantage=home, k_factor=k,
                        mov_dampener=damp, season_regression=regr,
                        home_advantage_mode=mode,
                        home_advantage_window=args.window)
        history = EloModel(resolver, cfg).run(fct)

        holdout = evaluate(history, from_season=args.holdout_from)
        overall = evaluate(history, from_season=BURN_IN_UNTIL)

        rows.append({
            "home": home, "k": k, "damp": damp, "regr": regr, "mode": mode,
            "holdout_brier": round(holdout["brier"], 5),
            "holdout_bias": round(holdout["bias"], 4),
            "holdout_acc": round(holdout["accuracy"], 4),
            "overall_brier": round(overall["brier"], 5),
            "overall_bias": round(overall["bias"], 4),
        })

        if i % 5 == 0 or i == len(grid):
            rate = (time.monotonic() - started) / i
            print(f"  {i}/{len(grid)} combinations "
                  f"({rate:.1f}s each, ~{rate * (len(grid) - i):.0f}s left)")

    results = pd.DataFrame(rows).sort_values("holdout_brier")

    print(f"\n--- best {args.top} by held-out Brier ---")
    print(results.head(args.top).to_string(index=False))

    best = results.iloc[0]
    print(f"\n--- lowest absolute bias ---")
    least_biased = results.reindex(
        results["holdout_bias"].abs().sort_values().index)
    print(least_biased.head(5).to_string(index=False))

    print("\n--- how each parameter moves the score, averaged over the rest ---")
    for col in ("home", "k", "damp", "regr", "mode"):
        if results[col].nunique() > 1:
            marginal = results.groupby(col)[
                ["holdout_brier", "holdout_bias"]].mean().round(5)
            print(f"\n  {col}:")
            print(marginal.to_string())

    print(f"\n--- calibration at the best settings "
          f"(home={best['home']}, k={best['k']}) ---")
    cfg = EloConfig(home_advantage=best["home"], k_factor=best["k"],
                    mov_dampener=best["damp"],
                    season_regression=best["regr"],
                    home_advantage_mode=best["mode"],
                    home_advantage_window=args.window)
    history = EloModel(resolver, cfg).run(fct)
    holdout_rows = history[history["season"] >= args.holdout_from]
    print(calibration(holdout_rows).to_string(index=False))

    print(f"\nSuggested EloConfig:")
    print(f"    EloConfig(home_advantage={best['home']:.0f}, "
          f"k_factor={best['k']:.0f}, mov_dampener={best['damp']}, "
          f"season_regression={best['regr']},")
    print(f"              home_advantage_mode={best['mode']!r})")
    print("\nA grid search over a few thousand matches will always find "
          "something\nslightly better than the default. Prefer a round number "
          "near the best\nover its exact value, and be suspicious of any "
          "improvement under ~0.002.")


if __name__ == "__main__":
    main()
