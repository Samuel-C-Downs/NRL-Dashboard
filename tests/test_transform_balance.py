"""Competitive balance tests.

Mostly checked against constructed leagues whose balance is known by
design, since the point of the measure is that 1.0 means "coin toss".
"""

import numpy as np
import pandas as pd
import pytest

from nrl.transform import brier_skill_score, competitive_balance


def league(season_results: dict, season: int = 2020, games: int = 20):
    """Build fct_team_match-shaped rows from {club: win_pct}."""
    rows = []
    mid = 1
    for club, win_pct in season_results.items():
        wins = round(win_pct * games)
        for i in range(games):
            rows.append({
                "match_id": mid,
                "season": season,
                "club_id": club,
                "result": "W" if i < wins else "L",
            })
            mid += 1
    return pd.DataFrame(rows)


# --- Noll-Scully ----------------------------------------------------------


def test_perfectly_even_league_scores_near_one():
    """Every club on 50% is LESS spread than chance, so below 1.0.

    A real coin-toss league still shows scatter; this fixture has none,
    which is why the floor is 0 rather than 1.
    """
    df = league({f"c{i}": 0.5 for i in range(10)})
    assert competitive_balance(df)["noll_scully"].iloc[0] == 0.0


def test_lopsided_league_scores_high():
    df = league({"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.0,
                 "e": 1.0, "f": 0.0})
    assert competitive_balance(df)["noll_scully"].iloc[0] > 3.0


def test_more_spread_means_higher_score():
    tight = league({"a": 0.55, "b": 0.5, "c": 0.45, "d": 0.5})
    wide = league({"a": 0.9, "b": 0.6, "c": 0.4, "d": 0.1})
    assert (competitive_balance(wide)["noll_scully"].iloc[0]
            > competitive_balance(tight)["noll_scully"].iloc[0])


def test_coin_toss_league_scores_about_one():
    """The measure's definition: simulate genuine coin tosses."""
    rng = np.random.default_rng(42)
    rows, mid = [], 1
    for club in range(16):
        for _ in range(24):
            rows.append({"match_id": mid, "season": 2020,
                         "club_id": f"c{club}",
                         "result": "W" if rng.random() < 0.5 else "L"})
            mid += 1
    score = competitive_balance(pd.DataFrame(rows))["noll_scully"].iloc[0]
    assert 0.7 < score < 1.4, score


def test_draws_count_as_half():
    drawn = pd.DataFrame([
        {"match_id": i, "season": 2020, "club_id": "a", "result": "D"}
        for i in range(10)
    ] + [
        {"match_id": 100 + i, "season": 2020, "club_id": c, "result": "D"}
        for i in range(10) for c in ("b", "c", "d")
    ])
    # All clubs on exactly 50% via draws -> no spread at all.
    assert competitive_balance(drawn)["noll_scully"].iloc[0] == 0.0


def test_unplayed_matches_ignored():
    df = league({f"c{i}": 0.5 for i in range(6)})
    df.loc[df.index[:20], "result"] = None
    assert len(competitive_balance(df)) == 1


def test_clubs_below_the_games_threshold_dropped():
    df = league({"a": 0.5, "b": 0.5, "c": 0.5, "d": 0.5, "e": 0.5})
    short = pd.DataFrame([{"match_id": 9999, "season": 2020,
                           "club_id": "cameo", "result": "W"}])
    out = competitive_balance(pd.concat([df, short]))
    assert out["clubs"].iloc[0] == 5


def test_season_with_too_few_clubs_skipped():
    df = league({"a": 0.6, "b": 0.4})
    assert competitive_balance(df).empty


def test_empty_input_is_safe():
    empty = pd.DataFrame(columns=["match_id", "season", "club_id", "result"])
    assert competitive_balance(empty).empty


def test_each_season_reported_separately():
    df = pd.concat([league({f"c{i}": 0.5 for i in range(6)}, season=2019),
                    league({"a": 0.9, "b": 0.8, "c": 0.2, "d": 0.1,
                            "e": 0.5, "f": 0.5}, season=2020)])
    out = competitive_balance(df).set_index("season")
    assert len(out) == 2
    assert out.loc[2020, "noll_scully"] > out.loc[2019, "noll_scully"]


# --- Brier skill score ----------------------------------------------------


def test_perfect_predictions_score_one():
    assert brier_skill_score(np.array([1.0, 0.0, 1.0]),
                             np.array([1.0, 0.0, 1.0])) == pytest.approx(1.0)


def test_predicting_the_base_rate_scores_zero():
    actual = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    base = np.full_like(actual, actual.mean())
    assert brier_skill_score(base, actual) == pytest.approx(0.0)


def test_worse_than_the_base_rate_goes_negative():
    actual = np.array([1.0, 1.0, 0.0, 0.0])
    backwards = np.array([0.1, 0.1, 0.9, 0.9])
    assert brier_skill_score(backwards, actual) < 0


def test_skill_is_undefined_without_variation():
    actual = np.array([1.0, 1.0, 1.0])
    assert np.isnan(brier_skill_score(np.array([0.8, 0.8, 0.8]), actual))


def test_empty_input_is_nan():
    assert np.isnan(brier_skill_score(np.array([]), np.array([])))
