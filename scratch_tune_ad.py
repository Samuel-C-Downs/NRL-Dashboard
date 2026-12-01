"""Scratch: tune the attack/defence parameters against held-out seasons.

    python scratch_tune_ad.py
    python scratch_tune_ad.py --k 0.02,0.03,0.04,0.05 --regression 0.2,0.3

Same method as scratch_tune.py: every run walks all of history, because the
ratings carry forward, and only the scoring window is held out.

What is different here is the diagnostic. Alongside Brier this reports the
Murphy decomposition, which splits a Brier score into the two things that
cause it:

    brier = reliability - resolution + uncertainty

    reliability  calibration error -- LOWER is better
    resolution   discrimination    -- HIGHER is better
    uncertainty  the base rate's own variance, not the model's doing

They answer different questions, and k moves them differently. Resolution
depends only on how well the model RANKS clubs, so it is unaffected by how
extreme the probabilities are -- a monotone stretch leaves it alone.
Reliability is where overconfidence shows up. So a high k that pushes
predictions toward the extremes inflates reliability while resolution barely
moves, and Brier alone cannot tell you that is what happened.
"""

from __future__ import annotations

import argparse
import itertools
import time

import pandas as pd

from nrl.config import SILVER_DIR
from nrl.transform import AttackDefenceConfig, AttackDefenceModel, ClubResolver
from nrl.transform.elo import calibration, evaluate

BURN_IN_UNTIL = 1930


def floats(text: str) -> list[float]:
    return [float(v) for v in text.split(",") if v.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", default="0.02,0.03,0.04,0.05,0.06,0.08")
    ap.add_argument("--regression", default="0.15,0.25,0.35")
    ap.add_argument("--mode", default="rolling",
                    help="comma-separated: fixed, rolling, or both")
    ap.add_argument("--holdout-from", type=int, default=2011)
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    fct = pd.read_parquet(SILVER_DIR / "fct_match.parquet")
    resolver = ClubResolver.load()
    modes = [m.strip() for m in args.mode.split(",") if m.strip()]

    grid = list(itertools.product(floats(args.k), floats(args.regression),
                                  modes))
    print(f"{int(fct['result_type'].eq('played').sum()):,} played matches")
    print(f"scoring on {args.holdout_from}+ ; burn-in before {BURN_IN_UNTIL}")
    print(f"{len(grid)} combinations\n")

    rows = []
    started = time.monotonic()
    for i, (k, regr, mode) in enumerate(grid, 1):
        cfg = AttackDefenceConfig(k_factor=k, season_regression=regr,
                                  home_advantage_mode=mode)
        history = AttackDefenceModel(resolver, cfg).run(fct)
        hold = evaluate(history, from_season=args.holdout_from)
        overall = evaluate(history, from_season=BURN_IN_UNTIL)
        rows.append({
            "k": k, "regr": regr, "mode": mode,
            "holdout_brier": round(hold["brier"], 5),
            "reliability": round(hold["reliability"], 5),
            "resolution": round(hold["resolution"], 5),
            "pred_sd": round(hold["prediction_sd"], 4),
            "holdout_bias": round(hold["bias"], 4),
            "holdout_acc": round(hold["accuracy"], 4),
            "overall_brier": round(overall["brier"], 5),
        })
        if i % 6 == 0 or i == len(grid):
            rate = (time.monotonic() - started) / i
            print(f"  {i}/{len(grid)} ({rate:.1f}s each, "
                  f"~{rate * (len(grid) - i):.0f}s left)")

    results = pd.DataFrame(rows).sort_values("holdout_brier")
    print(f"\n--- best {args.top} by held-out Brier ---")
    print(results.head(args.top).to_string(index=False))

    print("\n--- what k trades off, averaged over the rest ---")
    marginal = results.groupby("k")[
        ["holdout_brier", "reliability", "resolution", "pred_sd",
         "holdout_acc"]].mean().round(5)
    print(marginal.to_string())
    print("\n  pred_sd rises with k: the ratings spread further apart, so "
          "the")
    print("  predictions get more extreme. Watch where that stops helping:")
    print("    reliability climbing  -> overconfident, k is too high")
    print("    resolution falling    -> the ratings are now tracking noise")
    print("  Resolution measures RANKING only, so it is unmoved by how "
          "extreme the")
    print("  numbers are -- it falls only when a worse k genuinely orders "
          "the clubs")
    print("  less well. Brier is lowest where the two balance.")

    for col in ("regr", "mode"):
        if results[col].nunique() > 1:
            print(f"\n  {col}:")
            print(results.groupby(col)[["holdout_brier", "reliability",
                                        "resolution"]].mean().round(5)
                  .to_string())

    best = results.iloc[0]
    print(f"\n--- calibration at k={best['k']}, regression={best['regr']} ---")
    cfg = AttackDefenceConfig(k_factor=best["k"],
                              season_regression=best["regr"],
                              home_advantage_mode=best["mode"])
    history = AttackDefenceModel(resolver, cfg).run(fct)
    print(calibration(history[history["season"] >= args.holdout_from])
          .to_string(index=False))

    print("\nSuggested AttackDefenceConfig:")
    print(f"    AttackDefenceConfig(k_factor={best['k']}, "
          f"season_regression={best['regr']},")
    print(f"                        home_advantage_mode={best['mode']!r})")
    print("\nPrefer a round number near the best over its exact value, and "
          "treat any\nimprovement under ~0.002 Brier as noise at this sample "
          "size.")


if __name__ == "__main__":
    main()
