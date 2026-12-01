"""Scratch: the fitted score model, and a three-way comparison.

    python scratch_score_model.py
    python scratch_score_model.py --window 10 --half-life 3

Reads data/silver/fct_match.parquet, fits club parameters once per season
from the preceding seasons, writes predictions back to silver, and compares
all three models on the same held-out metric. Run scratch_build.py first.

Takes a minute or two: one GLM fit per season, 119 of them.
"""

import argparse
import logging

import pandas as pd

from nrl.config import GOLD_DIR, SILVER_DIR
from nrl.transform import (
    ClubResolver,
    ScoreModel,
    ScoreModelConfig,
    build_duckdb,
    margin_distribution,
)
from nrl.transform.elo import calibration, evaluate

BURN_IN_UNTIL = 1930
HOLDOUT_FROM = 2011


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--half-life", type=float, default=2.0)
    ap.add_argument("--ridge", type=float, default=1.0)
    ap.add_argument("--shrinkage", type=float, default=0.80,
                    help="shrink fitted club effects before predicting; "
                         "1.0 disables")
    ap.add_argument("--refit-rounds", type=int, default=4,
                    help="refit every N rounds within a season; 0 means "
                         "once per season")
    ap.add_argument("--poisson", action="store_true",
                    help="no overdispersion correction")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")

    cfg = ScoreModelConfig(window=args.window,
                           half_life_seasons=args.half_life,
                           ridge=args.ridge,
                           prediction_shrinkage=args.shrinkage,
                           refit_every_rounds=args.refit_rounds or None,
                           use_negative_binomial=not args.poisson)
    print(f"config: window={cfg.window} half_life={cfg.half_life_seasons} "
          f"ridge={cfg.ridge} shrinkage={cfg.prediction_shrinkage} "
          f"refit_every={cfg.refit_every_rounds} "
          f"dist={'poisson' if args.poisson else 'negative binomial'}")

    fct = pd.read_parquet(SILVER_DIR / "fct_match.parquet")
    resolver = ClubResolver.load()
    model = ScoreModel(resolver, cfg)
    pred = model.run(fct)

    scored = evaluate(pred, from_season=BURN_IN_UNTIL)
    print(f"\n{len(pred):,} matches predicted, "
          f"{pred['season'].nunique()} seasons")
    print(f"scored on {BURN_IN_UNTIL}+ ({scored['matches']:,} matches)")
    print(f"  Brier       {scored['brier']:.4f}")
    print(f"  accuracy    {scored['accuracy']:.4f}")
    print(f"  bias        {scored['bias']:+.4f}")
    print(f"  reliability {scored['reliability']:.5f}  (calibration error)")
    print(f"  resolution  {scored['resolution']:.5f}  (discrimination)")

    # ------------------------------------------------- three-way comparison
    others = {
        "Elo": SILVER_DIR / "fct_elo.parquet",
        "attack/def": SILVER_DIR / "fct_attack_defence.parquet",
    }
    available = {name: pd.read_parquet(p) for name, p in others.items()
                 if p.exists()}
    if available:
        print("\n--- three models, same metric ---")
        for window, label in ((BURN_IN_UNTIL, f"{BURN_IN_UNTIL}+"),
                              (HOLDOUT_FROM, f"{HOLDOUT_FROM}+")):
            print(f"\n  {label}")
            header = f"    {'':<13}" + "".join(
                f"{n:>13}" for n in list(available) + ["score model"])
            print(header)
            scores = {n: evaluate(df, from_season=window)
                      for n, df in available.items()}
            scores["score model"] = evaluate(pred, from_season=window)
            for metric in ("brier", "accuracy", "bias", "reliability",
                           "resolution"):
                line = f"    {metric:<13}"
                for name in scores:
                    line += f"{scores[name][metric]:>13.5f}"
                print(line)
        print("\n  brier, bias, reliability: lower is better")
        print("  accuracy, resolution: higher is better")

    print(f"\n--- calibration, {BURN_IN_UNTIL}+ ---")
    print(calibration(pred[pred["season"] >= BURN_IN_UNTIL])
          .to_string(index=False))

    # --------------------------------------------------- fitted parameters
    fits = model.fit_table()
    print("\n--- fitted parameters by decade ---")
    print(fits.assign(decade=(fits["season"] // 10) * 10)
          .groupby("decade").agg(
              seasons=("season", "size"),
              baseline_points=("baseline_points", "mean"),
              home_advantage_pct=("home_advantage_pct", "mean"),
              shrinkage=("shrinkage", "mean"),
              alpha=("alpha", "mean"),
              clubs=("clubs", "mean"),
          ).round(2).to_string())
    print("\n  baseline_points     expected score for an average club")
    print("  home_advantage_pct  how much more the home side scores")
    print("  alpha               overdispersion; 0 would be Poisson")

    if not fits["converged"].all():
        failed = fits[~fits["converged"]]["season"].tolist()
        print(f"\n  WARNING: {len(failed)} fit(s) did not converge: {failed}")

    clubs = model.club_table()
    print("\n--- best fitted attacks (club-seasons) ---")
    top = clubs.nlargest(10, "attack_pct").copy()
    top["club_name"] = top["club_id"].map(
        lambda c: resolver.clubs[c].club_name if c in resolver.clubs else c)
    print(top[["club_name", "season", "attack_pct", "defence_pct"]]
          .to_string(index=False))

    print("\n--- best fitted defences (club-seasons) ---")
    top = clubs.nlargest(10, "defence_pct").copy()
    top["club_name"] = top["club_id"].map(
        lambda c: resolver.clubs[c].club_name if c in resolver.clubs else c)
    print(top[["club_name", "season", "defence_pct", "attack_pct"]]
          .to_string(index=False))

    # ------------------------------------------- what only this model can do
    print("\n--- the thing the other two models cannot do ---")
    recent = pred[pred["season"].eq(pred["season"].max())].head(3)
    for match in recent.itertuples(index=False):
        md = margin_distribution(match.home_mean, match.away_mean, match.alpha)
        likely = md.loc[md["probability"].idxmax()]
        print(f"\n  match {match.match_id}: "
              f"{match.home_club_id} v {match.away_club_id}")
        print(f"    expected score   {match.expected_home_score:.1f} - "
              f"{match.expected_away_score:.1f}")
        print(f"    win / draw / loss  {match.p_home_win:.3f} / "
              f"{match.p_draw:.3f} / {match.p_away_win:.3f}")
        print(f"    home by 13+      {match.p_home_by_13:.3f}")
        print(f"    likeliest margin {int(likely['margin']):+d} "
              f"(p={likely['probability']:.3f})")
        print(f"    actual margin    {match.margin:+d}")

    pred.to_parquet(SILVER_DIR / "fct_score_model.parquet", index=False)
    fits.to_parquet(SILVER_DIR / "dim_score_fit.parquet", index=False)
    clubs.to_parquet(SILVER_DIR / "fct_score_club.parquet", index=False)
    print(f"\nwrote {SILVER_DIR / 'fct_score_model.parquet'}")
    print(f"wrote {SILVER_DIR / 'dim_score_fit.parquet'}")
    print(f"wrote {SILVER_DIR / 'fct_score_club.parquet'}")
    build_duckdb(SILVER_DIR, GOLD_DIR / "nrl.duckdb")
    print(f"rebuilt {GOLD_DIR / 'nrl.duckdb'}")


if __name__ == "__main__":
    main()
