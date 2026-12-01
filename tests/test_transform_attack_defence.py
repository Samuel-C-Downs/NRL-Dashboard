"""Attack/defence rating tests.

The headline test plants distinct attack and defence profiles in synthetic
seasons and checks the model tells them apart -- a shootout side from a
stonewall side. That is the whole reason for splitting one rating into two,
so it is the thing worth proving.
"""

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nrl.transform import (
    AttackDefenceConfig,
    AttackDefenceModel,
    ClubResolver,
    best_by_dimension,
    build_ad_season,
    league_scoring_rate,
)

MEAN_POINTS = 16.0


@pytest.fixture(scope="module")
def resolver():
    return ClubResolver.load(Path("reference"))


def match(mid, season, home, away, hs, as_, *, seq=1, neutral=False,
          finals=False):
    return {
        "match_id": mid, "season": season, "match_seq": seq,
        "match_date": dt.date(season, 3, 1),
        "home_club_id": home, "away_club_id": away,
        "home_score": hs, "away_score": as_, "margin": hs - as_,
        "is_finals": finals, "is_neutral_venue": neutral,
        "result_type": "played",
    }


def synthetic(profiles, seasons=range(1990, 2027), seed=4, home=3.0):
    """Balanced fixtures from planted (attack, defence) profiles."""
    rng = np.random.default_rng(seed)
    rows, mid = [], 1
    for season in seasons:
        seq = 1
        clubs = list(profiles)
        for i, first in enumerate(clubs):
            for second in clubs[i + 1:]:
                for h, a in ((first, second), (second, first)):
                    ah, dh = profiles[h]
                    aa, da = profiles[a]
                    hs = int(rng.poisson(max(MEAN_POINTS + ah - da + home / 2, 2)))
                    as_ = int(rng.poisson(max(MEAN_POINTS + aa - dh - home / 2, 2)))
                    rows.append(match(mid, season, h, a, hs, as_, seq=seq))
                    mid += 1
                    seq += 1
    return pd.DataFrame(rows)


PROFILES = {
    "penrith": (8, 8),        # strong both ways
    "parramatta": (8, -8),    # scores freely, leaks freely
    "melbourne": (-8, 8),     # low-scoring, hard to beat
    "brisbane": (-8, -8),     # weak both ways
    "canberra": (0, 0),
    "cronulla": (0, 0),
}


@pytest.fixture(scope="module")
def planted(resolver):
    history = AttackDefenceModel(resolver).run(synthetic(PROFILES))
    season = build_ad_season(history)
    recent = season[season["season"] >= 2020]
    return history, recent.groupby("club_id")[["attack", "defence"]].mean()


# --- the point of the exercise --------------------------------------------


def test_attack_and_defence_are_told_apart(planted):
    """A shootout side and a stonewall side are opposite, not similar."""
    _, final = planted
    assert final.loc["parramatta", "attack"] > final.loc["melbourne", "attack"]
    assert final.loc["melbourne", "defence"] > final.loc["parramatta", "defence"]


def test_signs_match_the_planted_profiles(planted):
    _, final = planted
    for club, (attack, defence) in PROFILES.items():
        if attack:
            assert np.sign(final.loc[club, "attack"]) == np.sign(attack), club
        if defence:
            assert np.sign(final.loc[club, "defence"]) == np.sign(defence), club


def test_average_clubs_stay_near_zero(planted):
    _, final = planted
    for club in ("canberra", "cronulla"):
        assert abs(final.loc[club, "attack"]) < 2.0
        assert abs(final.loc[club, "defence"]) < 2.0


def test_ratings_are_in_points(planted):
    """Readable units are the reason for an additive model rather than Elo:
    a +8 attack should land in single digits, not hundreds."""
    _, final = planted
    assert final["attack"].abs().max() < 20
    assert final["defence"].abs().max() < 20


# --- mechanics ------------------------------------------------------------


def test_outscoring_expectation_lifts_attack_and_drops_their_defence(resolver):
    rows = [match(1, 2020, "penrith", "cronulla", 60, 0)]
    hist = AttackDefenceModel(resolver).run(pd.DataFrame(rows))
    by_club = hist.set_index("club_id")
    assert by_club.loc["penrith", "attack_after"] > by_club.loc["penrith", "attack_before"]
    assert by_club.loc["cronulla", "defence_after"] < by_club.loc["cronulla", "defence_before"]


def test_keeping_them_out_lifts_defence(resolver):
    rows = [match(1, 2020, "penrith", "cronulla", 0, 0)]
    hist = AttackDefenceModel(resolver).run(pd.DataFrame(rows))
    by_club = hist.set_index("club_id")
    assert by_club.loc["penrith", "defence_after"] > by_club.loc["penrith", "defence_before"]
    assert by_club.loc["cronulla", "defence_after"] > by_club.loc["cronulla", "defence_before"]


def test_two_rows_per_match(resolver):
    hist = AttackDefenceModel(resolver).run(
        pd.DataFrame([match(1, 2020, "penrith", "cronulla", 20, 10)]))
    assert len(hist) == 2


def test_unplayed_matches_skipped(resolver):
    df = pd.DataFrame([match(1, 2020, "penrith", "cronulla", 20, 10)])
    df.loc[0, "result_type"] = "scheduled"
    assert AttackDefenceModel(resolver).run(df).empty


def test_neutral_venue_removes_the_home_bonus(resolver):
    normal = AttackDefenceModel(resolver).run(
        pd.DataFrame([match(1, 2020, "penrith", "cronulla", 20, 10)]))
    neutral = AttackDefenceModel(resolver).run(
        pd.DataFrame([match(1, 2020, "penrith", "cronulla", 20, 10,
                            neutral=True)]))
    assert normal.iloc[0]["home_advantage_points"] != 0
    assert neutral.iloc[0]["home_advantage_points"] == 0


def test_expected_margin_is_symmetric(resolver):
    hist = AttackDefenceModel(resolver).run(
        pd.DataFrame([match(1, 2020, "penrith", "cronulla", 20, 10)]))
    assert hist.iloc[0]["expected_margin"] == -hist.iloc[1]["expected_margin"]


def test_win_probability_follows_expected_margin(planted):
    history, _ = planted
    favoured = history[history["expected_margin"] > 10]["win_probability"]
    against = history[history["expected_margin"] < -10]["win_probability"]
    assert favoured.mean() > 0.6
    assert against.mean() < 0.4


def test_regression_pulls_ratings_toward_zero(resolver):
    rows = [match(i, 2020, "penrith", "cronulla", 50, 0, seq=i)
            for i in range(1, 21)]
    rows.append(match(99, 2021, "penrith", "cronulla", 20, 18, seq=1))
    hist = AttackDefenceModel(resolver).run(pd.DataFrame(rows))
    penrith = hist[hist["club_id"].eq("penrith")]
    end_2020 = penrith[penrith["season"].eq(2020)]["attack_after"].iloc[-1]
    start_2021 = penrith[penrith["season"].eq(2021)]["attack_before"].iloc[0]
    assert 0 < start_2021 < end_2020


def test_regression_can_be_switched_off(resolver):
    cfg = AttackDefenceConfig(season_regression=0.0)
    rows = [match(1, 2020, "penrith", "cronulla", 50, 0),
            match(2, 2021, "penrith", "cronulla", 20, 18)]
    hist = AttackDefenceModel(resolver, cfg).run(pd.DataFrame(rows))
    penrith = hist[hist["club_id"].eq("penrith")]
    assert penrith[penrith["season"].eq(2020)]["attack_after"].iloc[-1] == \
        pytest.approx(penrith[penrith["season"].eq(2021)]["attack_before"].iloc[0])


# --- era normalisation ----------------------------------------------------


def test_scoring_rate_is_backward_looking():
    """A season must not be normalised by its own scoring rate: that leaks
    information from the matches being predicted."""
    low = synthetic({"penrith": (0, 0), "cronulla": (0, 0),
                     "melbourne": (0, 0), "brisbane": (0, 0)},
                    seasons=range(1970, 1991))
    rates_before = league_scoring_rate(low, window=10, min_matches=50)

    tampered = low.copy()
    late = tampered["season"] >= 1985
    tampered.loc[late, "home_score"] = 100
    tampered.loc[late, "away_score"] = 100
    rates_after = league_scoring_rate(tampered, window=10, min_matches=50)

    for season in range(1975, 1985):
        assert rates_before[season] == pytest.approx(rates_after[season]), season
    assert rates_after[1990] > rates_before[1990]


def test_early_seasons_use_the_fallback_rate():
    df = synthetic({"penrith": (0, 0), "cronulla": (0, 0)},
                   seasons=range(2000, 2011))
    rates = league_scoring_rate(df, window=10, min_matches=10_000)
    assert all(v == pytest.approx(16.0) for v in rates.values())


def test_ratings_survive_a_scoring_era_change(resolver):
    """A try went from three points to four in 1983. Normalising against the
    recent mean should keep ratings comparable either side of that."""
    rng = np.random.default_rng(7)
    rows, mid = [], 1
    for season in range(1970, 2001):
        base = 12.0 if season < 1983 else 22.0     # the scoring step change
        seq = 1
        for _ in range(30):
            hs = int(rng.poisson(base + 6))        # penrith always stronger
            as_ = int(rng.poisson(base - 6))
            rows.append(match(mid, season, "penrith", "cronulla", hs, as_,
                              seq=seq))
            mid += 1
            seq += 1
    hist = AttackDefenceModel(resolver).run(pd.DataFrame(rows))
    season = build_ad_season(hist)
    penrith = season[season["club_id"].eq("penrith")].set_index("season")

    # Same relative strength on both sides of the change, so the rating
    # should not jump when raw scores do.
    before = penrith.loc[1978:1982, "attack"].mean()
    after = penrith.loc[1990:1995, "attack"].mean()
    assert abs(after - before) < 4.0, (before, after)


# --- derived tables -------------------------------------------------------


def test_season_table_ranks_each_dimension(planted):
    history, _ = planted
    season = build_ad_season(history)
    latest = season[season["season"].eq(season["season"].max())]
    assert latest.loc[latest["attack_rank"].idxmin(), "attack"] == \
        latest["attack"].max()
    assert latest.loc[latest["defence_rank"].idxmin(), "defence"] == \
        latest["defence"].max()


def test_best_attack_and_best_defence_differ(resolver):
    """If the two dimensions always returned the same club, splitting the
    rating would have bought nothing.

    Uses its own profiles: the shared fixture plants a club strong at both,
    which would legitimately top both lists and prove nothing either way.
    """
    profiles = {
        "parramatta": (12, -6),    # best attack, poor defence
        "melbourne": (-6, 12),     # best defence, poor attack
        "canberra": (0, 0),
        "cronulla": (0, 0),
    }
    history = AttackDefenceModel(resolver).run(synthetic(profiles, seed=11))
    season = build_ad_season(history)

    best_attack = best_by_dimension(season, resolver, "attack", 1)
    best_defence = best_by_dimension(season, resolver, "defence", 1)
    assert best_attack.loc[0, "club_id"] == "parramatta"
    assert best_defence.loc[0, "club_id"] == "melbourne"


def test_best_by_dimension_names_clubs(planted, resolver):
    history, _ = planted
    out = best_by_dimension(build_ad_season(history), resolver, "attack", 3)
    assert "club_name" in out.columns
    assert out["club_name"].notna().all()
    assert len(out) == 3


def test_defaults_are_the_tuned_configuration():
    """From the held-out grid search, not convention. Changing them should
    fail here first."""
    cfg = AttackDefenceConfig()
    assert cfg.k_factor == 0.06
    assert cfg.season_regression == 0.30
    assert cfg.home_advantage_mode == "rolling"
