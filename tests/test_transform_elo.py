"""Elo tests.

Mostly properties that must hold regardless of parameters -- conservation,
direction, symmetry -- plus the two lineage rules, which are the parts
specific to this competition.
"""

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from nrl.transform import (
    ClubResolver,
    EloConfig,
    EloModel,
    brier_score,
    build_elo_season,
    evaluate,
    expected_score,
)


@pytest.fixture(scope="module")
def resolver():
    return ClubResolver.load(Path("reference"))


def frame(rows):
    """Build a minimal fct_match-shaped frame."""
    out = pd.DataFrame(rows)
    out["result_type"] = "played"
    if "is_finals" not in out:
        out["is_finals"] = False
    if "match_seq" not in out:
        out["match_seq"] = range(1, len(out) + 1)
    if "match_date" not in out:
        out["match_date"] = dt.date(2020, 3, 1)
    return out


def one(home, away, margin, season=2020, **kw):
    return dict(match_id=kw.pop("match_id", 1), season=season,
                home_club_id=home, away_club_id=away, margin=margin, **kw)


# --- the maths ------------------------------------------------------------


def test_equal_ratings_give_even_odds():
    assert expected_score(1500, 1500) == pytest.approx(0.5)


def test_four_hundred_points_is_ten_to_one():
    assert expected_score(1900, 1500) == pytest.approx(10 / 11, abs=1e-6)


def test_expectations_sum_to_one():
    assert expected_score(1600, 1450) + expected_score(1450, 1600) == \
        pytest.approx(1.0)


# --- conservation and direction -------------------------------------------


def test_rating_is_zero_sum(resolver):
    """Whatever the winner gains, the loser loses."""
    hist = EloModel(resolver).run(frame([one("penrith", "parramatta", 20)]))
    assert hist["rating_change"].sum() == pytest.approx(0.0, abs=0.01)


def test_winner_gains_loser_loses(resolver):
    hist = EloModel(resolver).run(frame([one("penrith", "parramatta", 20)]))
    by_club = hist.set_index("club_id")["rating_change"]
    assert by_club["penrith"] > 0
    assert by_club["parramatta"] < 0


def test_draw_moves_ratings_toward_each_other(resolver):
    """From equal ratings a draw should change nothing much."""
    hist = EloModel(resolver).run(frame([one("penrith", "parramatta", 0)]))
    changes = hist["rating_change"].abs()
    assert (changes < 2.0).all()


def test_bigger_margin_moves_rating_further(resolver):
    small = EloModel(resolver).run(frame([one("penrith", "parramatta", 2)]))
    large = EloModel(resolver).run(frame([one("penrith", "parramatta", 40)]))
    assert large["rating_change"].abs().max() > small["rating_change"].abs().max()


def test_margin_can_be_switched_off(resolver):
    cfg = EloConfig(use_margin=False)
    small = EloModel(resolver, cfg).run(frame([one("penrith", "parramatta", 2)]))
    large = EloModel(resolver, cfg).run(frame([one("penrith", "parramatta", 40)]))
    assert small["rating_change"].abs().max() == \
        pytest.approx(large["rating_change"].abs().max())


def test_upset_moves_more_than_expected_result(resolver):
    """Beating a much stronger club should be worth more.

    k is pinned: the comparison depends on the ratings having pulled apart
    first, so a change to the tuned default should not silently alter what
    this is testing."""
    rows = [one("penrith", "parramatta", 30, match_id=i, match_seq=i)
            for i in range(1, 21)]
    hist = EloModel(resolver, EloConfig(k_factor=20)).run(frame(rows))
    # Penrith is now well clear; an upset loss should cost it heavily.
    gain_when_expected = hist[hist["club_id"].eq("penrith")]["rating_change"].iloc[-1]
    rows.append(one("parramatta", "penrith", 1, match_id=21, match_seq=21))
    hist2 = EloModel(resolver, EloConfig(k_factor=20)).run(frame(rows))
    upset_gain = hist2[hist2["club_id"].eq("parramatta")]["rating_change"].iloc[-1]
    assert upset_gain > gain_when_expected


def test_finals_move_ratings_further(resolver):
    normal = EloModel(resolver).run(frame([one("penrith", "parramatta", 10)]))
    final = EloModel(resolver).run(
        frame([dict(one("penrith", "parramatta", 10), is_finals=True)]))
    assert final["rating_change"].abs().max() > \
        normal["rating_change"].abs().max()


def test_home_advantage_makes_away_wins_worth_more(resolver):
    home_win = EloModel(resolver).run(frame([one("penrith", "parramatta", 10)]))
    away_win = EloModel(resolver).run(frame([one("penrith", "parramatta", -10)]))
    assert away_win["rating_change"].abs().max() > \
        home_win["rating_change"].abs().max()


# --- seasons --------------------------------------------------------------


def test_season_regression_pulls_toward_the_mean(resolver):
    rows = [one("penrith", "parramatta", 40, season=2020, match_id=i, match_seq=i)
            for i in range(1, 16)]
    rows.append(one("penrith", "parramatta", 1, season=2021,
                    match_id=99, match_seq=1))
    hist = EloModel(resolver).run(frame(rows))

    penrith = hist[hist["club_id"].eq("penrith")]
    end_2020 = penrith[penrith["season"].eq(2020)]["rating_after"].iloc[-1]
    start_2021 = penrith[penrith["season"].eq(2021)]["rating_before"].iloc[0]
    assert 1500 < start_2021 < end_2020


def test_regression_can_be_switched_off(resolver):
    cfg = EloConfig(season_regression=0.0)
    rows = [one("penrith", "parramatta", 40, season=2020, match_id=1, match_seq=1),
            one("penrith", "parramatta", 1, season=2021, match_id=2, match_seq=1)]
    hist = EloModel(resolver, cfg).run(frame(rows))
    penrith = hist[hist["club_id"].eq("penrith")]
    assert penrith[penrith["season"].eq(2020)]["rating_after"].iloc[-1] == \
        pytest.approx(penrith[penrith["season"].eq(2021)]["rating_before"].iloc[0])


# --- lineage --------------------------------------------------------------


def test_expansion_club_starts_below_average(resolver):
    hist = EloModel(resolver).run(frame([one("dolphins", "penrith", 5)]))
    dolphins = hist[hist["club_id"].eq("dolphins")]
    assert dolphins["rating_before"].iloc[0] == 1400.0


def test_joint_venture_inherits_strength_not_record(resolver):
    """Wests Tigers does not inherit Balmain's record, but in 2000 it had
    Balmain's players -- so it should not start as an expansion club."""
    rows = [
        one("balmain", "penrith", 40, season=1999, match_id=1, match_seq=1),
        one("western-suburbs", "penrith", 40, season=1999, match_id=2, match_seq=2),
        one("wests-tigers", "penrith", 1, season=2000, match_id=3, match_seq=1),
    ]
    hist = EloModel(resolver).run(frame(rows))
    start = hist[hist["club_id"].eq("wests-tigers")]["rating_before"].iloc[0]
    assert start > 1400.0, "joint venture should not be seeded as expansion"


def test_seeding_from_predecessors_can_be_switched_off(resolver):
    cfg = EloConfig(seed_from_predecessors=False)
    rows = [
        one("balmain", "penrith", 40, season=1999, match_id=1, match_seq=1),
        one("wests-tigers", "penrith", 1, season=2000, match_id=2, match_seq=1),
    ]
    hist = EloModel(resolver, cfg).run(frame(rows))
    assert hist[hist["club_id"].eq("wests-tigers")]["rating_before"].iloc[0] == 1400.0


# --- outputs --------------------------------------------------------------


def test_two_rows_per_match(resolver):
    hist = EloModel(resolver).run(frame([one("penrith", "parramatta", 10)]))
    assert len(hist) == 2


def test_unplayed_matches_are_skipped(resolver):
    df = frame([one("penrith", "parramatta", 10)])
    df.loc[0, "result_type"] = "scheduled"
    assert EloModel(resolver).run(df).empty


def test_season_table_ranks_clubs(resolver):
    rows = [one("penrith", "parramatta", 30, match_id=i, match_seq=i)
            for i in range(1, 6)]
    season = build_elo_season(EloModel(resolver).run(frame(rows)))
    assert list(season.sort_values("season_rank")["club_id"]) == \
        ["penrith", "parramatta"]


def test_brier_score_beats_a_coin_flip(resolver):
    """A model that predicts the stronger side should beat 0.25."""
    rows = [one("penrith", "parramatta", 20, match_id=i, match_seq=i)
            for i in range(1, 41)]
    assert brier_score(EloModel(resolver).run(frame(rows))) < 0.25


# --- evaluation metrics ---------------------------------------------------


def test_evaluate_reports_expected_metrics(resolver):
    rows = [one("penrith", "parramatta", 12, match_id=i, match_seq=i)
            for i in range(1, 31)]
    metrics = evaluate(EloModel(resolver).run(frame(rows)))
    assert metrics["matches"] == 30
    assert 0.0 <= metrics["brier"] <= 1.0
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["mean_actual"] == pytest.approx(1.0)


def test_evaluate_window_restricts_seasons(resolver):
    rows = [one("penrith", "parramatta", 10, season=2000 + i // 10,
                match_id=i, match_seq=i) for i in range(1, 31)]
    history = EloModel(resolver).run(frame(rows))
    assert evaluate(history)["matches"] == 30
    assert evaluate(history, from_season=2002)["matches"] < 30


def test_evaluate_empty_window_is_safe(resolver):
    history = EloModel(resolver).run(frame([one("penrith", "parramatta", 10)]))
    assert evaluate(history, from_season=2100) == {"matches": 0}


def test_raising_home_advantage_reduces_positive_bias(resolver):
    """The mechanism the tuner relies on: more home advantage means more
    predicted home wins, so the gap to actual narrows."""
    rows = [one("penrith", "parramatta", 8 if i % 3 else -8,
                match_id=i, match_seq=i) for i in range(1, 61)]
    df = frame(rows)
    biases = [
        evaluate(EloModel(resolver, EloConfig(
            home_advantage=h, home_advantage_mode="fixed")).run(df))["bias"]
        for h in (0, 50, 100, 150)
    ]
    assert biases == sorted(biases, reverse=True), biases


def test_elo_recovers_a_planted_home_advantage(resolver):
    """Validation by construction: simulate seasons where the true home
    advantage is known, and confirm the sweep lands near it.

    Deliberately coarse -- the point is that the search is not pointing in
    the wrong direction, and Brier is only weakly sensitive to this
    parameter in the first place."""
    import random

    import numpy as np

    random.seed(11)
    np.random.seed(11)

    clubs = ["penrith", "parramatta", "melbourne", "brisbane",
             "canberra", "cronulla"]
    strength = {c: s for c, s in zip(clubs, [220, 120, 60, -40, -140, -220])}
    true_home = 80.0

    rows, mid = [], 1
    for season in range(1990, 2021):
        seq = 1
        for i, first in enumerate(clubs):
            for second in clubs[i + 1:]:
                # Each pair meets twice, once at each ground. Without this
                # the home side is also the stronger side, and the sweep
                # credits strength to home advantage.
                for home, away in ((first, second), (second, first)):
                    p = 1 / (1 + 10 ** ((strength[away]
                                         - (strength[home] + true_home)) / 400))
                    won = random.random() < p
                    margin = int(np.random.gamma(2.5, 6)) + 1
                    rows.append(one(home, away, margin if won else -margin,
                                    season=season, match_id=mid, match_seq=seq))
                    mid += 1
                    seq += 1

    df = frame(rows)
    scores = {}
    for home in (0.0, 80.0, 300.0):
        history = EloModel(resolver, EloConfig(
            home_advantage=home, home_advantage_mode="fixed")).run(df)
        scores[home] = evaluate(history, from_season=1995)["brier"]

    # The planted value must beat wildly wrong ones in both directions.
    assert scores[80.0] < scores[0.0], scores
    assert scores[80.0] < scores[300.0], scores


# --- rolling home advantage -----------------------------------------------
# Home advantage has shrunk over the century: the value that fits 2011+
# leaves a positive bias across 1930+. "rolling" mode re-derives it each
# season from the seasons before it.


def synthetic_seasons(home_by_season, clubs=None, seed=5):
    """Balanced fixtures where each season has its own true home advantage."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    clubs = clubs or ["penrith", "parramatta", "melbourne", "brisbane",
                      "canberra", "cronulla", "dolphins", "balmain"]
    strength = {c: s for c, s in
                zip(clubs, range(200, 200 - 50 * len(clubs), -50))}

    rows, mid = [], 1
    for season, true_home in sorted(home_by_season.items()):
        seq = 1
        for i, first in enumerate(clubs):
            for second in clubs[i + 1:]:
                for home, away in ((first, second), (second, first)):
                    p = 1 / (1 + 10 ** ((strength[away]
                                         - (strength[home] + true_home)) / 400))
                    won = random.random() < p
                    margin = int(np.random.gamma(2.5, 6)) + 1
                    rows.append(one(home, away, margin if won else -margin,
                                    season=season, match_id=mid, match_seq=seq))
                    mid += 1
                    seq += 1
    return frame(rows)


def test_win_rate_converts_to_rating_points():
    from nrl.transform.elo import home_advantage_from_win_rate
    assert home_advantage_from_win_rate(0.5) == pytest.approx(0.0)
    assert home_advantage_from_win_rate(0.57) == pytest.approx(49.0, abs=1.0)


def test_rolling_tracks_a_changing_home_advantage():
    from nrl.transform.elo import rolling_home_advantage

    df = synthetic_seasons({s: (150.0 if s < 1990 else 0.0)
                            for s in range(1970, 2011)})
    derived = rolling_home_advantage(df, window=10, min_matches=100)

    # Mid-way through the high era, and well after the drop.
    assert derived[1985] > 100
    assert derived[2005] < 40


def test_rolling_falls_back_before_there_is_history():
    from nrl.transform.elo import rolling_home_advantage

    df = synthetic_seasons({s: 60.0 for s in range(2000, 2011)})
    derived = rolling_home_advantage(df, window=10, min_matches=100,
                                     default=50.0)
    assert derived[2000] == 50.0


def test_rolling_is_strictly_backward_looking():
    """A season must never be fitted on its own results, or on later ones.

    The check: rewrite every result from 2000 onward, and confirm the
    1990s values are untouched.
    """
    from nrl.transform.elo import rolling_home_advantage

    base = synthetic_seasons({s: 60.0 for s in range(1985, 2011)})
    before = rolling_home_advantage(base, window=10, min_matches=100)

    tampered = base.copy()
    late = tampered["season"] >= 2000
    tampered.loc[late, "margin"] = tampered.loc[late, "margin"].abs()  # all home wins
    after = rolling_home_advantage(tampered, window=10, min_matches=100)

    for season in range(1990, 2000):
        assert before[season] == pytest.approx(after[season]), season
    assert after[2010] > before[2010]   # the tampering did show up later


def test_rolling_mode_records_the_value_it_used(resolver):
    df = synthetic_seasons({s: 60.0 for s in range(1990, 2011)})
    cfg = EloConfig(home_advantage_mode="rolling",
                    home_advantage_window=10,
                    home_advantage_min_matches=100)
    history = EloModel(resolver, cfg).run(df)
    assert "home_advantage" in history.columns
    assert history["home_advantage"].nunique() > 1


def test_rolling_beats_fixed_when_the_advantage_shifts(resolver):
    """The case that motivated it: an era change the fixed value cannot fit."""
    df = synthetic_seasons({s: (150.0 if s < 1990 else 10.0)
                            for s in range(1970, 2011)})

    fixed = EloModel(resolver, EloConfig(
        home_advantage=80.0, k_factor=12,
        home_advantage_mode="fixed")).run(df)
    rolling = EloModel(resolver, EloConfig(
        home_advantage=80.0, k_factor=12, home_advantage_mode="rolling",
        home_advantage_window=10, home_advantage_min_matches=100)).run(df)

    fixed_score = evaluate(fixed, from_season=1985)
    rolling_score = evaluate(rolling, from_season=1985)
    assert rolling_score["brier"] < fixed_score["brier"], (
        fixed_score, rolling_score)
    assert abs(rolling_score["bias"]) < abs(fixed_score["bias"])


def test_defaults_are_the_tuned_configuration(resolver):
    """The defaults come from the held-out grid search, not convention.
    Changing them should be a deliberate act that fails this test first."""
    cfg = EloConfig()
    assert cfg.k_factor == 12.0
    assert cfg.home_advantage_mode == "rolling"
    assert cfg.home_advantage == 50.0


def test_fixed_mode_holds_one_value(resolver):
    df = synthetic_seasons({s: 50.0 for s in range(2000, 2006)})
    history = EloModel(resolver, EloConfig(
        home_advantage_mode="fixed")).run(df)
    assert history["home_advantage"].nunique() == 1


# --- the home advantage table ---------------------------------------------


def test_home_advantage_table_shape():
    from nrl.transform import build_home_advantage_table

    df = synthetic_seasons({s: 60.0 for s in range(1990, 2011)})
    table = build_home_advantage_table(df)
    assert list(table.columns) == ["season", "matches", "home_win_rate",
                                   "home_advantage_implied",
                                   "home_advantage", "is_derived"]
    assert len(table) == 21
    assert table["home_win_rate"].between(0, 1).all()


def test_home_advantage_table_marks_the_fallback():
    """Early seasons have no window behind them and use the default."""
    from nrl.transform import build_home_advantage_table

    df = synthetic_seasons({s: 60.0 for s in range(2000, 2011)})
    table = build_home_advantage_table(df).set_index("season")
    assert not table.loc[2000, "is_derived"]
    assert table.loc[2010, "is_derived"]


def test_home_advantage_table_tracks_a_decline():
    from nrl.transform import build_home_advantage_table

    df = synthetic_seasons({s: (160.0 if s < 1990 else 0.0)
                            for s in range(1970, 2011)})
    table = build_home_advantage_table(
        df, EloConfig(home_advantage_min_matches=100)).set_index("season")
    assert table.loc[1985, "home_advantage"] > \
        table.loc[2005, "home_advantage"]


def test_home_advantage_table_is_empty_without_results():
    from nrl.transform import build_home_advantage_table

    df = synthetic_seasons({2000: 50.0})
    df["result_type"] = "scheduled"
    assert build_home_advantage_table(df).empty


def test_implied_and_used_home_advantage_are_separate_columns():
    """The lagged value the model used, and what the season's own results
    imply, are different numbers. Reporting one as the other was a real bug:
    grouped by decade, the lagged column described the decade before it."""
    from nrl.transform import build_home_advantage_table

    df = synthetic_seasons({s: (160.0 if s < 1990 else 0.0)
                            for s in range(1970, 2011)})
    table = build_home_advantage_table(
        df, EloConfig(home_advantage_min_matches=100)).set_index("season")

    # 1991: its own results reflect the new, low advantage; the value the
    # model used still carries the old, high era in its window.
    assert table.loc[1991, "home_advantage_implied"] < 60
    assert table.loc[1991, "home_advantage"] > 80


# --- Murphy decomposition -------------------------------------------------
# Splits a Brier score into calibration error and discrimination, which k
# pulls in opposite directions. Brier alone cannot say which side of the
# optimum you are on.


def test_calibrated_but_uninformative_model():
    """Always predicting the base rate: honest, but separates nothing."""
    import numpy as np

    from nrl.transform import murphy_decomposition

    rng = np.random.default_rng(1)
    actual = (rng.random(4000) < 0.6).astype(float)
    d = murphy_decomposition(np.full(4000, actual.mean()), actual)
    assert d["reliability"] < 0.001
    assert d["resolution"] < 0.001


def test_perfect_model_has_full_resolution():
    import numpy as np

    from nrl.transform import murphy_decomposition

    actual = np.array([1.0] * 500 + [0.0] * 500)
    d = murphy_decomposition(actual.copy(), actual)
    assert d["reliability"] < 1e-9
    assert d["resolution"] == pytest.approx(d["uncertainty"], abs=1e-9)


def test_overconfidence_shows_up_as_reliability():
    """Stretching honest probabilities toward the extremes buys resolution
    and costs calibration -- the exact trade k controls.

    The fixture needs genuine uncertainty: outcomes are drawn FROM the true
    probability, so reporting it is honest. (Reporting 0.65 for an outcome
    that is always 1 would be underconfident, not honest, and would score
    worse than an extreme forecast.)
    """
    import numpy as np

    from nrl.transform import murphy_decomposition

    rng = np.random.default_rng(3)
    true_p = rng.uniform(0.2, 0.8, 20_000)
    actual = (rng.random(20_000) < true_p).astype(float)

    honest = true_p
    stretched = np.clip(0.5 + (true_p - 0.5) * 2.5, 0.01, 0.99)

    h = murphy_decomposition(honest, actual, bins=20)
    o = murphy_decomposition(stretched, actual, bins=20)

    # Overconfidence lands entirely in reliability.
    assert o["reliability"] > 100 * h["reliability"], (h, o)
    assert o["prediction_sd"] > h["prediction_sd"]

    # And NOT in resolution: a monotone stretch preserves the ranking, and
    # resolution measures only how well the model ranks. This is why the
    # two components separate cleanly -- a miscalibrated model can still be
    # perfectly discriminating, and recalibrating it costs nothing.
    assert o["resolution"] == pytest.approx(h["resolution"], abs=0.002)


def test_decomposition_reconstructs_the_brier_score():
    """brier = reliability - resolution + uncertainty, by construction."""
    import numpy as np

    from nrl.transform import murphy_decomposition

    rng = np.random.default_rng(5)
    actual = (rng.random(3000) < 0.57).astype(float)
    predicted = np.clip(actual * 0.5 + rng.random(3000) * 0.5, 0.02, 0.98)
    d = murphy_decomposition(predicted, actual, bins=20)
    brier = float(((predicted - actual) ** 2).mean())
    rebuilt = d["reliability"] - d["resolution"] + d["uncertainty"]
    # Binning makes this approximate rather than exact.
    assert rebuilt == pytest.approx(brier, abs=0.01)


def test_evaluate_includes_the_decomposition(resolver):
    rows = [one("penrith", "parramatta", 12, match_id=i, match_seq=i)
            for i in range(1, 41)]
    metrics = evaluate(EloModel(resolver).run(frame(rows)))
    for key in ("reliability", "resolution", "uncertainty", "prediction_sd"):
        assert key in metrics


def test_empty_decomposition_is_safe():
    import numpy as np

    from nrl.transform import murphy_decomposition
    assert murphy_decomposition(np.array([]), np.array([])) == {}
