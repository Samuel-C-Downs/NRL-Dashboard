"""Competitive balance: how even the competition was, season by season.

This matters for reading any model's output. A prediction model scores worse
against an even competition than a lopsided one, so a rising Brier score may
mean the sport got healthier rather than the model got worse. Measuring
balance separately keeps those apart.

Noll-Scully is the standard measure in sports economics. It compares the
actual spread of win percentages to the spread you would see if every match
were a coin toss:

    noll_scully = sd(win_pct) / (0.5 / sqrt(games_per_club))

    1.0  every match a coin toss -- no persistent difference between clubs
    2.0  twice the spread chance alone would produce
    4.0  a competition of a few dominant clubs and a tail

It uses nothing but results, so it is independent of Elo and of any
parameter choice. Major leagues typically sit between 1.5 and 2.5.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Below this a club's win percentage is too noisy to mean anything -- a
# side that played three games and won two is not a 67% team.
MIN_GAMES = 5

# Noll-Scully compares clubs to each other, so it needs enough of them.
MIN_CLUBS = 4

RESULT_POINTS = {"W": 1.0, "D": 0.5, "L": 0.0}


def competitive_balance(team_match: pd.DataFrame,
                        min_games: int = MIN_GAMES,
                        min_clubs: int = MIN_CLUBS) -> pd.DataFrame:
    """One row per season: win-percentage spread and Noll-Scully.

    Takes `fct_team_match` (two rows per match, one per club). Unplayed
    matches are ignored, and a draw counts as half a win -- the same
    convention the Elo model uses, so the two are comparable.
    """
    played = team_match[team_match["result"].notna()].copy()
    if played.empty:
        return pd.DataFrame(columns=["season", "clubs", "games_per_club",
                                     "win_pct_sd", "ideal_sd", "noll_scully"])

    played["won"] = played["result"].map(RESULT_POINTS)

    per_club = (played.groupby(["season", "club_id"])
                .agg(games=("won", "size"), win_pct=("won", "mean"))
                .reset_index())
    per_club = per_club[per_club["games"] >= min_games]

    rows = []
    for season, block in per_club.groupby("season"):
        if len(block) < min_clubs:
            continue
        mean_games = float(block["games"].mean())
        # Spread expected from chance alone: a coin-toss league still shows
        # some separation, and it shrinks as clubs play more games.
        ideal_sd = 0.5 / np.sqrt(mean_games)
        actual_sd = float(block["win_pct"].std(ddof=0))
        rows.append({
            "season": int(season),
            "clubs": len(block),
            "games_per_club": round(mean_games, 1),
            "win_pct_sd": round(actual_sd, 4),
            "ideal_sd": round(ideal_sd, 4),
            "noll_scully": round(actual_sd / ideal_sd, 3) if ideal_sd else np.nan,
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        out["season"] = out["season"].astype("Int64")
        out["clubs"] = out["clubs"].astype("Int64")
    return out


def brier_skill_score(predicted: np.ndarray, actual: np.ndarray) -> float:
    """How much better than always predicting the base rate.

    The reference forecast is the mean outcome of the same matches, so this
    is comparable across eras of differing evenness in a way raw Brier is
    not. Zero means the model adds nothing beyond the base rate; negative
    means it is actively worse.
    """
    predicted = np.asarray(predicted, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if actual.size == 0:
        return float("nan")

    model = float(((predicted - actual) ** 2).mean())
    reference = float(((actual.mean() - actual) ** 2).mean())
    if reference == 0:
        return float("nan")
    return 1.0 - model / reference
