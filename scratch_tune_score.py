"""Scratch: tune the score model, with the refit cadence as the main lever.

    python scratch_tune_score.py
    python scratch_tune_score.py --refit 1,2,4 --shrinkage 0.7,0.8,0.9

Slower than the other two tuners: every combination refits the GLM several
times per season across 116 seasons. A cadence of 1 means a fit per round,
which is around 3,000 fits -- start with the coarser grid.

The cadence is the interesting parameter. Elo and the attack/defence model
update after every match, so by late in a season they know that year's form.
This model only knows what it knew at its last fit, and that showed up as
lower resolution rather than worse calibration. Refitting more often should
close the gap; where it stops helping is the honest limit of a fitted model
against an updating one.
"""

from __future__ import annotations

import argparse
import itertools
import time

import pandas as pd

from nrl.config import SILVER_DIR
from nrl.transform import ClubResolver, ScoreModel, ScoreModelConfig
from nrl.transform.elo import calibration, evaluate

BURN_IN_UNTIL = 1930


def floats(text: str) -> list[float]:
    return [float(v) for v in text.split(",") if v.strip()]


def ints(text: str) -> list[int]:
    return [int(v) for v in text.split(",") if v.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", default="2,4,8",
                    help="rounds between refits; 0 means once per season")
    ap.add_argument("--shrinkage", default="0.7,0.8,0.9")
    ap.add_argument("--half-life", default="2.0")
    ap.add_argument("--window", default="8")
    ap.add_argument("--ridge", default="1.0")
    ap.add_argument("--holdout-from", type=int, default=2011)
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    fct = pd.read_parquet(SILVER_DIR / "fct_match.parquet")
    resolver = ClubResolver.load()

    grid = list(itertools.product(
        ints(args.refit), floats(args.shrinkage), floats(args.half_life),
        ints(args.window), floats(args.ridge)))

    print(f"{int(fct['result_type'].eq('played').sum()):,} played matches")
    print(f"scoring on {args.holdout_from}+ ; burn-in before {BURN_IN_UNTIL}")
    print(f"{len(grid)} combinations -- each one refits across every season\n")

    rows = []
    started = time.monotonic()
    for i, (refit, shrink, half_life, window, ridge) in enumerate(grid, 1):
        cfg = ScoreModelConfig(
            window=window, half_life_seasons=half_life, ridge=ridge,
            prediction_shrinkage=shrink,
            refit_every_rounds=refit or None)
        pred = ScoreModel(resolver, cfg).run(fct)
        if pred.empty:
            continue
        hold = evaluate(pred, from_season=args.holdout_from)
        overall = evaluate(pred, from_season=BURN_IN_UNTIL)
        rows.append({
            "refit": refit or "season", "shrink": shrink,
            "half_life": half_life, "window": window, "ridge": ridge,
            "holdout_brier": round(hold["brier"], 5),
            "reliability": round(hold["reliability"], 5),
            "resolution": round(hold["resolution"], 5),
            "holdout_bias": round(hold["bias"], 4),
            "holdout_acc": round(hold["accuracy"], 4),
            "overall_brier": round(overall["brier"], 5),
        })
        elapsed = time.monotonic() - started
        print(f"  {i}/{len(grid)}  refit={refit or 'season'} "
              f"shrink={shrink} -> brier {hold['brier']:.5f} "
              f"({elapsed / i:.0f}s each, ~{elapsed / i * (len(grid) - i):.0f}s left)")

    results = pd.DataFrame(rows).sort_values("holdout_brier")
    print(f"\n--- best {args.top} by held-out Brier ---")
    print(results.head(args.top).to_string(index=False))

    for col in ("refit", "shrink", "half_life", "window", "ridge"):
        if results[col].nunique() > 1:
            print(f"\n  {col}:")
            print(results.groupby(col)[
                ["holdout_brier", "reliability", "resolution", "holdout_acc"]
            ].mean().round(5).to_string())

    print("\n  Watch resolution against refit: if it keeps climbing as the "
          "cadence\n  tightens, the model is still starved of current form. "
          "If it flattens,\n  that is the structural limit of fitting rather "
          "than updating.")

    best = results.iloc[0]
    print(f"\n--- calibration at the best settings ---")
    cfg = ScoreModelConfig(
        window=int(best["window"]), half_life_seasons=best["half_life"],
        ridge=best["ridge"], prediction_shrinkage=best["shrink"],
        refit_every_rounds=(None if best["refit"] == "season"
                            else int(best["refit"])))
    pred = ScoreModel(resolver, cfg).run(fct)
    print(calibration(pred[pred["season"] >= args.holdout_from])
          .to_string(index=False))

    print("\nSuggested ScoreModelConfig:")
    print(f"    ScoreModelConfig(window={int(best['window'])}, "
          f"half_life_seasons={best['half_life']},")
    print(f"                     ridge={best['ridge']}, "
          f"prediction_shrinkage={best['shrink']},")
    print(f"                     refit_every_rounds="
          f"{'None' if best['refit'] == 'season' else int(best['refit'])})")


if __name__ == "__main__":
    main()
