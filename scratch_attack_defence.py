"""Scratch: attack and defence ratings, and a comparison against Elo.

    python scratch_attack_defence.py
    python scratch_attack_defence.py --k 0.04 --regression 0.3

Reads data/silver/fct_match.parquet, walks every result, writes the ratings
back to silver and compares the model to Elo on the same held-out metric.
Run scratch_build.py first.

The comparison is the point. A second model is only worth carrying if it
either predicts better or answers questions the first one cannot -- and
attack/defence does the second even if it loses on the first, because "the
best defensive season in the sport's history" has no Elo equivalent.
"""

import argparse
import logging

import pandas as pd

from nrl.config import GOLD_DIR, SILVER_DIR
from nrl.transform import (
    AttackDefenceConfig,
    AttackDefenceModel,
    ClubResolver,
    best_by_dimension,
    build_ad_season,
    build_duckdb,
)
from nrl.transform.elo import calibration, evaluate

BURN_IN_UNTIL = 1930
HOLDOUT_FROM = 2011


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=float, default=0.06)
    ap.add_argument("--regression", type=float, default=0.25)
    ap.add_argument("--fixed-home", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")

    cfg = AttackDefenceConfig(
        k_factor=args.k,
        season_regression=args.regression,
        home_advantage_mode="fixed" if args.fixed_home else "rolling",
    )
    print(f"config: k={cfg.k_factor} regression={cfg.season_regression} "
          f"home={cfg.home_advantage_mode}")

    fct = pd.read_parquet(SILVER_DIR / "fct_match.parquet")
    resolver = ClubResolver.load()
    history = AttackDefenceModel(resolver, cfg).run(fct)
    season = build_ad_season(history)

    scored = evaluate(history, from_season=BURN_IN_UNTIL)
    print(f"\n{len(history):,} club-match ratings, "
          f"{history['season'].nunique()} seasons")
    print(f"scored on {BURN_IN_UNTIL}+ ({scored['matches']:,} matches)")
    print(f"  Brier    {scored['brier']:.4f}")
    print(f"  accuracy {scored['accuracy']:.4f}")
    print(f"  bias     {scored['bias']:+.4f}")

    # ---------------------------------------------------------- vs Elo
    elo_path = SILVER_DIR / "fct_elo.parquet"
    if elo_path.exists():
        elo = pd.read_parquet(elo_path)
        print(f"\n--- against Elo ---")
        print(f"  {'':<14}{'Elo':>12}{'attack/def':>14}{'diff':>12}")
        for window, label in ((BURN_IN_UNTIL, f"{BURN_IN_UNTIL}+"),
                              (HOLDOUT_FROM, f"{HOLDOUT_FROM}+")):
            e = evaluate(elo, from_season=window)
            a = evaluate(history, from_season=window)
            print(f"  {label}")
            for metric in ("brier", "accuracy", "bias"):
                print(f"    {metric:<12}{e[metric]:>12.4f}{a[metric]:>14.4f}"
                      f"{a[metric] - e[metric]:>+12.4f}")
        print("\n  A lower Brier is better; a smaller absolute bias is better.")
        print("  Losing narrowly on Brier is fine -- this model answers "
              "questions\n  Elo cannot, which is why both are kept.")

    print(f"\n--- calibration, {BURN_IN_UNTIL}+ ---")
    print(calibration(history[history["season"] >= BURN_IN_UNTIL])
          .to_string(index=False))

    print("\n--- best attacking seasons ---")
    print(best_by_dimension(season, resolver, "attack", 10)
          [["club_name", "season", "attack", "defence", "points_for",
            "matches"]].to_string(index=False))

    print("\n--- best defensive seasons ---")
    print(best_by_dimension(season, resolver, "defence", 10)
          [["club_name", "season", "defence", "attack", "points_against",
            "matches"]].to_string(index=False))

    print("\n--- most complete seasons (attack + defence) ---")
    print(best_by_dimension(season, resolver, "rating", 10)
          [["club_name", "season", "rating", "attack", "defence"]]
          .to_string(index=False))

    print("\n--- scoring era: league mean points per team ---")
    by_decade = (history.assign(decade=(history["season"] // 10) * 10)
                 .groupby("decade").agg(
                     league_mean=("league_mean_points", "mean"),
                     home_bonus=("home_advantage_points", "mean"),
                 ).round(2))
    print(by_decade.to_string())

    history.to_parquet(SILVER_DIR / "fct_attack_defence.parquet", index=False)
    season.to_parquet(SILVER_DIR / "fct_attack_defence_season.parquet",
                      index=False)
    print(f"\nwrote {SILVER_DIR / 'fct_attack_defence.parquet'}")
    print(f"wrote {SILVER_DIR / 'fct_attack_defence_season.parquet'}")
    build_duckdb(SILVER_DIR, GOLD_DIR / "nrl.duckdb")
    print(f"rebuilt {GOLD_DIR / 'nrl.duckdb'}")


if __name__ == "__main__":
    main()
