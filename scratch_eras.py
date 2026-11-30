"""Scratch: does one Elo model across 119 seasons actually make sense?

    python scratch_eras.py
    python scratch_eras.py --split 2020 --window 5

The worry is reasonable: the game of 1935 is not the game of 2026. Limited
interchange, the salary cap, the shot clock, six again -- the sport has been
repeatedly rewritten.

But it matters less for Elo than it would for most models, because Elo has
no features. It never sees a run metre, a penalty count or a possession
share, so a rule that changes how the game is played is invisible to it
unless it changes *who wins*. The ratings also update continuously, so the
model tracks drift rather than assuming it away.

What a rule change can do is alter how predictable results are, and that is
measurable. This script separates two things that a raw Brier score
conflates:

  model skill          how much better than guessing the base rate
  competitive balance  how unequal the clubs were in the first place

A more even competition produces worse predictions from any model. Without
separating these you cannot tell a degraded model from a healthier
competition. The Brier Skill Score handles the first; Noll-Scully, the
standard measure in sports economics, handles the second and does not
involve Elo at all.

Rule-change boundaries used below:
  1990  salary cap introduced
  2020  six again, from the COVID restart at Round 3 (28 May 2020), so 2020
        is a split season and is reported separately
  2021  six again extended to offside and 10-metre infringements
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd

from nrl.config import SILVER_DIR
from nrl.transform import (
    ClubResolver,
    EloConfig,
    EloModel,
    competitive_balance,
)
from nrl.transform.elo import evaluate

# Before this, clubs are still being seeded and ratings sit near their
# starting values, so nothing measured there says much.
BURN_IN_UNTIL = 1930


def outcomes(elo: pd.DataFrame) -> pd.DataFrame:
    """One row per match: what was predicted, what happened."""
    df = elo[elo["is_home"]].copy()
    df["actual"] = np.where(df["margin"] > 0, 1.0, 0.0)
    df.loc[df["margin"] == 0, "actual"] = 0.5
    df["sq_error"] = (df["win_probability"] - df["actual"]) ** 2
    df["picked_winner"] = ((df["win_probability"] > 0.5)
                           == (df["actual"] > 0.5))
    return df


def skill(group: pd.DataFrame) -> pd.Series:
    """Model performance for one slice of history.

    `skill` is the Brier Skill Score against a reference forecast that
    simply predicts the slice's own home win rate every time. Zero means
    the model adds nothing beyond knowing the base rate; 0.15 means it
    removes 15% of the reference error. Unlike raw Brier it is comparable
    across eras of differing evenness.
    """
    actual = group["actual"].to_numpy()
    brier = float(group["sq_error"].mean())
    reference = float(((actual.mean() - actual) ** 2).mean())
    decided = actual != 0.5
    return pd.Series({
        "matches": len(group),
        "home_win_rate": round(float(actual.mean()), 3),
        "brier": round(brier, 4),
        "baseline": round(reference, 4),
        "skill": round(1 - brier / reference, 4) if reference else np.nan,
        "accuracy": round(float(group.loc[decided, "picked_winner"].mean()), 4)
        if decided.any() else np.nan,
    })


def normal_two_sided_p(z: float) -> float:
    """Two-sided p-value for a z statistic, from the stdlib.

    Used in place of the exact t-distribution. With several hundred matches
    per group the two agree to about four decimal places, and it saves
    taking on scipy for a single test.
    """
    return math.erfc(abs(z) / math.sqrt(2.0))


def welch_t(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Welch's t-test: (t, approximate df, p).

    Welch rather than Student because the two periods have different
    variances and different sizes -- squared prediction errors spread
    wider in a lopsided era.
    """
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1) / na, b.var(ddof=1) / nb
    t = (a.mean() - b.mean()) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
    return t, df, normal_two_sided_p(t)


def pearson(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Correlation and its two-sided p-value, via Fisher's z transform."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 4:
        return float("nan"), float("nan")
    r = float(np.corrcoef(x, y)[0, 1])
    r = min(max(r, -0.999999), 0.999999)
    z = 0.5 * math.log((1 + r) / (1 - r)) * math.sqrt(n - 3)
    return r, normal_two_sided_p(z)


def compare(a: pd.DataFrame, b: pd.DataFrame, label_a: str, label_b: str) -> None:
    """Two periods side by side, with a test on the difference in Brier."""
    sa, sb = skill(a), skill(b)
    print(f"\n  {'':<16}{label_a:>14}{label_b:>14}{'diff':>12}")
    for metric in ("matches", "home_win_rate", "brier", "skill", "accuracy"):
        va, vb = sa[metric], sb[metric]
        diff = "" if metric == "matches" else f"{vb - va:+.4f}"
        print(f"  {metric:<16}{va:>14}{vb:>14}{diff:>12}")

    t, df, p = welch_t(a["sq_error"].to_numpy(), b["sq_error"].to_numpy())
    print(f"\n  Welch t-test on per-match squared error: "
          f"t={t:.2f}, df={df:.0f}, p={p:.3f}")
    print("  " + ("a real difference in predictability"
                  if p < 0.05 else
                  "not distinguishable from noise at these sample sizes"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, default=2020,
                    help="rule-change season; it is excluded as transitional")
    ap.add_argument("--window", type=int, default=5,
                    help="seasons either side of the split to compare")
    ap.add_argument("--recent", type=int, default=12,
                    help="how many recent seasons to list individually")
    args = ap.parse_args()

    elo = pd.read_parquet(SILVER_DIR / "fct_elo.parquet")
    team_match = pd.read_parquet(SILVER_DIR / "fct_team_match.parquet")
    results = outcomes(elo[elo["season"] >= BURN_IN_UNTIL])

    print(f"{len(results):,} matches from {BURN_IN_UNTIL} onward\n")

    # ---------------------------------------------------------------- eras
    print("=" * 74)
    print("1. MODEL PERFORMANCE BY DECADE")
    print("=" * 74)
    by_decade = (results.assign(decade=(results["season"] // 10) * 10)
                 .groupby("decade").apply(skill, include_groups=False))
    print(by_decade.to_string())
    print("\n  brier    lower is better; 0.25 is a coin flip")
    print("  baseline what you would score always predicting that decade's "
          "home win rate")
    print("  skill    1 - brier/baseline. How much the ratings add over "
          "knowing the base rate.")

    # ------------------------------------------------------- recent seasons
    print("\n" + "=" * 74)
    print(f"2. THE LAST {args.recent} SEASONS, INDIVIDUALLY")
    print("=" * 74)
    cutoff = int(results["season"].max()) - args.recent + 1
    by_season = (results[results["season"] >= cutoff]
                 .groupby("season").apply(skill, include_groups=False))
    print(by_season.to_string())

    # --------------------------------------------------- competitive balance
    print("\n" + "=" * 74)
    print("3. COMPETITIVE BALANCE (no model involved)")
    print("=" * 74)
    balance = competitive_balance(team_match)
    balance = balance[balance["season"] >= BURN_IN_UNTIL]
    by_decade_balance = (balance.assign(decade=(balance["season"] // 10) * 10)
                         .groupby("decade").agg(
                             seasons=("season", "size"),
                             clubs=("clubs", "mean"),
                             noll_scully=("noll_scully", "mean")).round(2))
    print(by_decade_balance.to_string())
    print("\n  noll_scully  1.0 = every match a coin toss. Higher = more "
          "unequal clubs.")
    print("               Falling over time means the competition is "
          "levelling up,")
    print("               which makes any model's job harder.")

    print(f"\n  recent seasons:")
    print(balance[balance["season"] >= cutoff]
          [["season", "clubs", "games_per_club", "noll_scully"]]
          .to_string(index=False))

    # --------------------------------------------------------- the rule change
    print("\n" + "=" * 74)
    print(f"4. SIX AGAIN: {args.split - args.window}-{args.split - 1} "
          f"vs {args.split + 1}-{int(results['season'].max())}")
    print("=" * 74)
    print(f"  {args.split} is excluded: the rule arrived mid-season at the "
          f"COVID restart.")

    before = results[results["season"].between(args.split - args.window,
                                               args.split - 1)]
    after = results[results["season"] > args.split]
    if len(before) and len(after):
        compare(before, after, f"{args.split - args.window}-{args.split - 1}",
                f"{args.split + 1}+")

        nb = balance[balance["season"].between(args.split - args.window,
                                               args.split - 1)]["noll_scully"]
        na = balance[balance["season"] > args.split]["noll_scully"]
        print(f"\n  Noll-Scully before {nb.mean():.2f} -> "
              f"after {na.mean():.2f}")

    # ------------------------------------- balance explains skill
    print("\n" + "=" * 74)
    print("5. IS SKILL DRIVEN BY RULE CHANGES, OR BY HOW EVEN THE CLUBS ARE?")
    print("=" * 74)
    print("  Model skill against competitive balance, one point per season.")
    print("  Balance is computed from results alone, so this is not "
          "circular.\n")

    per_season = (results.groupby("season").apply(skill, include_groups=False)
                  .reset_index())
    joined = per_season.merge(balance[["season", "noll_scully"]], on="season")
    joined = joined[joined["noll_scully"].notna() & joined["skill"].notna()]

    r, p = pearson(joined["noll_scully"], joined["skill"])
    print(f"  seasons        {len(joined)}")
    print(f"  correlation    r = {r:+.3f}   (p = {p:.4f})")
    print(f"  variance explained  r2 = {r * r:.3f}")
    print()
    if abs(r) > 0.4 and p < 0.01:
        print("  Skill tracks competitive balance. The model is not "
              "degrading over time:")
        print("  it scores worse when the clubs are closer together, which "
              "is a property")
        print("  of the competition rather than of the model.")
    else:
        print("  No strong relationship -- look elsewhere for what moves "
              "skill.")

    # Quartiles of balance, to show the relationship without assuming it
    # is linear.
    joined["balance_quartile"] = pd.qcut(
        joined["noll_scully"], 4,
        labels=["most even", "even", "uneven", "most uneven"])
    print("\n  grouped by how even the season was:")
    print(joined.groupby("balance_quartile", observed=True).agg(
        seasons=("season", "size"),
        noll_scully=("noll_scully", "mean"),
        skill=("skill", "mean"),
        accuracy=("accuracy", "mean"),
    ).round(3).to_string())

    # ------------------------------------------------------ era-specific k
    print("\n" + "=" * 74)
    print("6. DOES THE BEST k DIFFER BY ERA?")
    print("=" * 74)
    print("  If the modern game needed a different k, a single model across "
          "history\n  would be the wrong call. Each run walks all of history; "
          "only the\n  scoring window changes.\n")

    fct = pd.read_parquet(SILVER_DIR / "fct_match.parquet")
    resolver = ClubResolver.load()
    windows = {
        "1930-1989": (1930, 1989),
        "1990-2009": (1990, 2009),
        f"{args.split + 1}+": (args.split + 1, 2100),
    }
    rows = []
    for k in (8.0, 12.0, 16.0, 20.0):
        history = EloModel(resolver, EloConfig(k_factor=k)).run(fct)
        row = {"k": k}
        for name, (lo, hi) in windows.items():
            row[name] = round(
                evaluate(history, from_season=lo, to_season=hi)["brier"], 5)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("k")
    print(table.to_string())
    print("\n  best k per window: " + ", ".join(
        f"{name}={table[name].idxmin():.0f}" for name in windows))


if __name__ == "__main__":
    main()
