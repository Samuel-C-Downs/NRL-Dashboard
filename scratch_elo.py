"""Scratch: compute Elo ratings and look at whether they are any good.

    python scratch_elo.py
    python scratch_elo.py --no-margin --k 24    # try other parameters

Reads data/silver/fct_match.parquet, walks every result from 1908, writes
the ratings back to silver, and prints peaks, upsets and a calibration
table. Run scratch_build.py first.
"""

import argparse
import logging

import pandas as pd

from nrl.config import GOLD_DIR, SILVER_DIR
from nrl.transform import (
    ClubResolver,
    EloConfig,
    EloModel,
    biggest_upsets,
    build_duckdb,
    build_elo_season,
    build_home_advantage_table,
    calibration,
    peak_ratings,
)
from nrl.transform.elo import evaluate

# Before this, clubs are still being seeded and nearly every rating sits at
# its starting value, which distorts any calibration that includes them.
BURN_IN_UNTIL = 1930

logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=float, default=12.0)
    ap.add_argument("--home", type=float, default=50.0)
    ap.add_argument("--regression", type=float, default=0.25)
    ap.add_argument("--no-margin", action="store_true")
    ap.add_argument("--fixed", action="store_true",
                    help="hold home advantage at --home for all seasons "
                         "instead of re-deriving it per season")
    ap.add_argument("--window", type=int, default=10,
                    help="seasons in the rolling window")
    args = ap.parse_args()

    cfg = EloConfig(
        k_factor=args.k,
        home_advantage=args.home,
        season_regression=args.regression,
        use_margin=not args.no_margin,
        home_advantage_mode="fixed" if args.fixed else "rolling",
        home_advantage_window=args.window,
    )
    print(f"config: k={cfg.k_factor} home={cfg.home_advantage} "
          f"({cfg.home_advantage_mode}) regression={cfg.season_regression} "
          f"margin={cfg.use_margin}")

    fct = pd.read_parquet(SILVER_DIR / "fct_match.parquet")
    resolver = ClubResolver.load()
    history = EloModel(resolver, cfg).run(fct)
    season = build_elo_season(history)

    print(f"\n{len(history):,} club-match ratings across "
          f"{history['season'].nunique()} seasons")

    scored = evaluate(history, from_season=BURN_IN_UNTIL)
    print(f"scored on {BURN_IN_UNTIL}+ ({scored['matches']:,} matches)")
    print(f"  Brier    {scored['brier']:.4f}   (0.25 = guessing)")
    print(f"  accuracy {scored['accuracy']:.4f}")
    print(f"  bias     {scored['bias']:+.4f}   "
          f"(predicted {scored['mean_predicted']:.3f} vs "
          f"actual {scored['mean_actual']:.3f})")

    print(f"\n--- calibration, {BURN_IN_UNTIL}+ ---")
    print(calibration(history[history["season"] >= BURN_IN_UNTIL])
          .to_string(index=False))

    print("\n--- home advantage by decade ---")
    home_table = build_home_advantage_table(fct, cfg)
    by_decade = home_table.assign(
        decade=(home_table["season"] // 10) * 10
    ).groupby("decade").agg(
        seasons=("season", "size"),
        home_win_rate=("home_win_rate", "mean"),
        implied=("home_advantage_implied", "mean"),
        used_lagged=("home_advantage", "mean"),
    ).round({"home_win_rate": 3, "implied": 1, "used_lagged": 1})
    print(by_decade.to_string())
    print("\n  home_win_rate  this decade's own matches, neutral venues "
          "excluded")
    print("  implied        rating points those same matches imply")
    print("  used_lagged    what the model actually used, derived from the "
          "10 seasons")
    print("                 BEFORE each one -- so it lags by design and "
          "describes the")
    print("                 preceding decade, not this row's")

    print("\n--- highest ratings ever reached ---")
    print(peak_ratings(history, resolver, top=12)
          [["club_name", "season", "match_date", "peak_rating"]]
          .to_string(index=False))

    print("\n--- biggest upsets ---")
    up = biggest_upsets(history, resolver, top=10)
    up["win_probability"] = (up["win_probability"] * 100).round(1)
    print(up[["season", "match_date", "club_name", "opponent_name",
              "margin", "win_probability"]].to_string(index=False))

    print("\n--- strongest club at the end of each decade ---")
    best = (season.sort_values(["season", "rating"], ascending=[True, False])
            .groupby("season").head(1))
    best = best[best["season"] % 10 == 0]
    best["club_name"] = best["club_id"].map(
        lambda c: resolver.clubs[c].club_name if c in resolver.clubs else c)
    print(best[["season", "club_name", "rating", "matches"]]
          .to_string(index=False))

    history.to_parquet(SILVER_DIR / "fct_elo.parquet", index=False)
    season.to_parquet(SILVER_DIR / "fct_elo_season.parquet", index=False)
    home_table.to_parquet(SILVER_DIR / "dim_home_advantage.parquet",
                          index=False)
    print(f"\nwrote {SILVER_DIR / 'fct_elo.parquet'}")
    print(f"wrote {SILVER_DIR / 'fct_elo_season.parquet'}")
    print(f"wrote {SILVER_DIR / 'dim_home_advantage.parquet'}")

    build_duckdb(SILVER_DIR, GOLD_DIR / "nrl.duckdb")
    print(f"rebuilt {GOLD_DIR / 'nrl.duckdb'}")


if __name__ == "__main__":
    main()
