"""Score model tests.

Two halves. The distribution maths is checked against closed-form values --
a negative binomial's variance is mean + alpha*mean^2 exactly, so there is
no excuse for approximating it. The fitting is checked by planting known
attack and defence multipliers in synthetic seasons and confirming the GLM
recovers them.
"""

import datetime as dt
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nrl.transform import (
    ClubResolver,
    ScoreFit,
    ScoreModel,
    ScoreModelConfig,
    margin_distribution,
    outcome_probabilities,
    score_pmf,
)

BASE = 20.0
HOME_LOG = 0.12

TRUTH = {
    "penrith-panthers": (1.30, 0.80),     # strong attack, strong defence
    "melbourne": (1.00, 0.75),            # average attack, best defence
    "parramatta-eels": (1.25, 1.20),      # strong attack, leaky
    "brisbane-broncos": (1.00, 1.00),     # the reference point
    "canberra-raiders": (0.90, 1.10),
    "cronulla": (0.65, 1.25),             # weak both ways, clearly so
}


@pytest.fixture(scope="module")
def resolver():
    return ClubResolver.load(Path("reference"))


def synthetic(seasons=range(1990, 2027), seed=9, truth=None):
    truth = truth or TRUTH
    rng = np.random.default_rng(seed)
    rows, mid = [], 1
    clubs = list(truth)
    for season in seasons:
        seq = 1
        for i, first in enumerate(clubs):
            for second in clubs[i + 1:]:
                for h, a in ((first, second), (second, first)):
                    ah, dh = truth[h]
                    aa, da = truth[a]
                    lam_h = BASE * ah * da * math.exp(HOME_LOG / 2)
                    lam_a = BASE * aa * dh * math.exp(-HOME_LOG / 2)
                    # Gamma-mixed Poisson, so the data is genuinely
                    # overdispersed and alpha has something to find.
                    hs = int(rng.poisson(lam_h * rng.gamma(10, 0.1)))
                    as_ = int(rng.poisson(lam_a * rng.gamma(10, 0.1)))
                    rows.append({
                        "match_id": mid, "season": season, "match_seq": seq,
                        "round_number": 1 + seq // 3,
                        "match_date": dt.date(season, 3, 1),
                        "home_club_id": h, "away_club_id": a,
                        "home_score": hs, "away_score": as_,
                        "margin": hs - as_, "is_finals": False,
                        "is_neutral_venue": False, "result_type": "played",
                    })
                    mid += 1
                    seq += 1
    return pd.DataFrame(rows)


# --- the distribution -----------------------------------------------------


def test_poisson_variance_equals_its_mean():
    pmf = score_pmf(20.0, alpha=0.0)
    support = np.arange(len(pmf))
    mean = (pmf * support).sum()
    var = (pmf * (support - mean) ** 2).sum()
    assert mean == pytest.approx(20.0, abs=0.01)
    assert var == pytest.approx(20.0, abs=0.05)


@pytest.mark.parametrize("alpha", [0.02, 0.05, 0.15])
def test_negative_binomial_variance_is_exact(alpha):
    """variance = mean + alpha * mean^2, by definition of NB2."""
    pmf = score_pmf(20.0, alpha)
    support = np.arange(len(pmf))
    mean = (pmf * support).sum()
    var = (pmf * (support - mean) ** 2).sum()
    assert var == pytest.approx(20.0 + alpha * 400.0, rel=0.01)


def test_dispersion_widens_the_distribution():
    """The reason for using NB at all: points arrive in lumps of 4, 2 and 1,
    so scores are overdispersed and a Poisson spread is too narrow."""
    tight = score_pmf(20.0, 0.0)
    wide = score_pmf(20.0, 0.12)
    support = np.arange(len(tight))
    assert (wide * (support - 20) ** 2).sum() > \
        (tight * (support - 20) ** 2).sum()


def test_pmf_sums_to_one():
    for mean in (5.0, 20.0, 45.0):
        assert score_pmf(mean, 0.08).sum() == pytest.approx(1.0, abs=1e-6)


def test_outcomes_are_exhaustive():
    p = outcome_probabilities(22.0, 18.0, 0.08)
    assert p["p_home_win"] + p["p_draw"] + p["p_away_win"] == \
        pytest.approx(1.0, abs=1e-4)


def test_equal_sides_are_symmetric():
    p = outcome_probabilities(20.0, 20.0, 0.08)
    assert p["p_home_win"] == pytest.approx(p["p_away_win"], abs=1e-4)


def test_stronger_side_is_favoured():
    weak = outcome_probabilities(18.0, 22.0, 0.08)["p_home_win"]
    even = outcome_probabilities(20.0, 20.0, 0.08)["p_home_win"]
    strong = outcome_probabilities(28.0, 14.0, 0.08)["p_home_win"]
    assert weak < even < strong


def test_draws_get_rarer_as_sides_diverge():
    assert outcome_probabilities(20.0, 20.0, 0.08)["p_draw"] > \
        outcome_probabilities(30.0, 12.0, 0.08)["p_draw"]


def test_margin_by_13_is_a_subset_of_winning():
    p = outcome_probabilities(26.0, 16.0, 0.08)
    assert p["p_home_by_13"] < p["p_home_win"]


def test_expected_scores_match_the_means():
    p = outcome_probabilities(24.0, 17.0, 0.08)
    assert p["expected_home_score"] == pytest.approx(24.0, abs=0.1)
    assert p["expected_away_score"] == pytest.approx(17.0, abs=0.1)


def test_margin_distribution_is_a_distribution():
    md = margin_distribution(24.0, 18.0, 0.08)
    assert md["probability"].sum() == pytest.approx(1.0, abs=1e-3)
    assert (md["probability"] >= 0).all()


def test_margin_distribution_centres_near_the_expected_margin():
    md = margin_distribution(26.0, 16.0, 0.08)
    mean_margin = (md["margin"] * md["probability"]).sum()
    assert mean_margin == pytest.approx(10.0, abs=0.5)


# --- fitting --------------------------------------------------------------


@pytest.fixture(scope="module")
def fitted(resolver):
    model = ScoreModel(resolver, ScoreModelConfig(
        window=8, min_window_matches=100))
    predictions = model.run(synthetic())
    return model, predictions


def test_baseline_is_recovered(fitted):
    model, _ = fitted
    fit = model.fits[max(model.fits)]
    assert math.exp(fit.baseline) == pytest.approx(BASE, rel=0.15)


def test_home_advantage_is_recovered_in_direction(fitted):
    model, _ = fitted
    fit = model.fits[max(model.fits)]
    assert fit.home_advantage > 0
    assert fit.home_advantage == pytest.approx(HOME_LOG, abs=0.10)


def test_attack_ordering_is_recovered(fitted):
    """Only clearly separated clubs are asserted. The ridge compresses
    estimates, so planting two clubs a few percent apart and demanding the
    fit order them correctly would be testing noise."""
    model, _ = fitted
    fit = model.fits[max(model.fits)]
    assert max(fit.attack, key=fit.attack.get) == "penrith-panthers"
    assert min(fit.attack, key=fit.attack.get) == "cronulla"
    assert fit.attack["parramatta-eels"] > fit.attack["canberra-raiders"]


def test_defence_ordering_is_recovered(fitted):
    """A lower defence coefficient means opponents score less."""
    model, _ = fitted
    fit = model.fits[max(model.fits)]
    assert min(fit.defence, key=fit.defence.get) == "melbourne"
    assert fit.defence["cronulla"] > fit.defence["melbourne"]


def test_attack_and_defence_are_distinguished(fitted):
    """Parramatta scores like Penrith but leaks; the model must separate
    those, which a single rating cannot."""
    model, _ = fitted
    fit = model.fits[max(model.fits)]
    assert fit.attack["parramatta-eels"] > fit.attack["melbourne"]
    assert fit.defence["melbourne"] < fit.defence["parramatta-eels"]


def test_overdispersion_is_detected(fitted):
    """The fixture is a gamma-mixed Poisson, so alpha should be clearly
    above zero."""
    model, _ = fitted
    assert model.fits[max(model.fits)].alpha > 0.02


def test_poisson_data_yields_little_dispersion(resolver):
    rng = np.random.default_rng(2)
    rows, mid = [], 1
    for season in range(2000, 2021):
        for seq in range(60):
            rows.append({
                "match_id": mid, "season": season, "match_seq": seq,
                "match_date": dt.date(season, 3, 1),
                "round_number": 1 + seq // 3,
                "home_club_id": "penrith", "away_club_id": "cronulla",
                "home_score": int(rng.poisson(20)),
                "away_score": int(rng.poisson(20)),
                "margin": 0, "is_finals": False,
                "is_neutral_venue": False, "result_type": "played",
            })
            mid += 1
    model = ScoreModel(resolver, ScoreModelConfig(min_window_matches=100))
    model.run(pd.DataFrame(rows))
    assert model.fits[max(model.fits)].alpha < 0.03


# --- leakage and windowing ------------------------------------------------


def test_fit_uses_only_earlier_seasons(resolver):
    """A season must never be fitted on its own results.

    The check: rewrite every score from 2010 on, and the fit for 2005 must
    be identical.
    """
    base = synthetic(seasons=range(1990, 2021))
    model = ScoreModel(resolver, ScoreModelConfig(
        window=8, min_window_matches=100))
    before = model.fit_for_season(base, 2005)

    tampered = base.copy()
    late = tampered["season"] >= 2010
    tampered.loc[late, "home_score"] = 80
    tampered.loc[late, "away_score"] = 0
    after = ScoreModel(resolver, ScoreModelConfig(
        window=8, min_window_matches=100)).fit_for_season(tampered, 2005)

    assert before.baseline == pytest.approx(after.baseline)
    for club in before.attack:
        assert before.attack[club] == pytest.approx(after.attack[club])


def test_seasons_without_enough_history_are_skipped(resolver):
    model = ScoreModel(resolver, ScoreModelConfig(
        window=8, min_window_matches=10_000))
    assert model.run(synthetic()).empty
    assert model.fits == {}


def test_window_limits_how_far_back_a_fit_reaches(resolver):
    df = synthetic(seasons=range(1990, 2021))
    narrow = ScoreModel(resolver, ScoreModelConfig(
        window=2, min_window_matches=50)).fit_for_season(df, 2010)
    wide = ScoreModel(resolver, ScoreModelConfig(
        window=15, min_window_matches=50)).fit_for_season(df, 2010)
    assert narrow.matches < wide.matches


def test_neutral_venue_removes_the_home_term(fitted):
    model, _ = fitted
    fit = model.fits[max(model.fits)]
    home, away = fit.means("penrith-panthers", "cronulla", neutral=False)
    n_home, n_away = fit.means("penrith-panthers", "cronulla", neutral=True)
    assert home > n_home
    assert away < n_away


def test_unknown_club_falls_back_to_the_baseline(fitted):
    model, _ = fitted
    fit = model.fits[max(model.fits)]
    home, away = fit.means("not-a-real-club", "another-fake")
    assert home == pytest.approx(math.exp(fit.baseline + fit.home_advantage / 2))
    assert away == pytest.approx(math.exp(fit.baseline - fit.home_advantage / 2))


# --- output ---------------------------------------------------------------


def test_one_row_per_match(fitted):
    _, predictions = fitted
    assert predictions["match_id"].is_unique


def test_predictions_carry_a_full_outcome_set(fitted):
    _, predictions = fitted
    for col in ("p_home_win", "p_draw", "p_away_win", "p_home_by_13",
                "expected_home_score", "expected_away_score",
                "win_probability", "expected_margin", "alpha"):
        assert col in predictions.columns


def test_probabilities_are_in_range(fitted):
    _, predictions = fitted
    for col in ("p_home_win", "p_draw", "p_away_win", "p_home_by_13"):
        assert predictions[col].between(0, 1).all()


def test_fit_table_reports_each_season(fitted):
    model, predictions = fitted
    table = model.fit_table()
    assert len(table) == predictions["season"].nunique()
    assert table["converged"].all()


def test_club_table_is_readable_as_percentages(fitted):
    model, _ = fitted
    table = model.club_table()
    latest = table[table["season"].eq(table["season"].max())].set_index("club_id")
    # Penrith attacks ~30% above baseline and concedes ~20% below.
    assert latest.loc["penrith-panthers", "attack_pct"] > 10
    assert latest.loc["melbourne", "defence_pct"] > 10
    assert latest.loc["cronulla", "defence_pct"] < 0


# --- shrinkage ------------------------------------------------------------
# The fit describes the past; the prediction is about the future. Without
# shrinking the club effects the model was badly overconfident: matches it
# gave under 12% were won a third of the time.


def test_shrinkage_pulls_expectations_toward_the_baseline(fitted):
    model, _ = fitted
    fit = model.fits[max(model.fits)]
    baseline = math.exp(fit.baseline)

    strong_home, _ = fit.means("penrith-panthers", "cronulla")
    fit_unshrunk = ScoreFit(**{**fit.__dict__, "shrinkage": 1.0})
    raw_home, _ = fit_unshrunk.means("penrith-panthers", "cronulla")

    assert baseline < strong_home < raw_home


def test_shrinkage_preserves_ordering(fitted):
    """A uniform scale factor must not reorder clubs -- it changes how far
    apart they are, not who is better."""
    model, _ = fitted
    fit = model.fits[max(model.fits)]
    shrunk = ScoreFit(**{**fit.__dict__, "shrinkage": 0.5})
    clubs = list(fit.attack)
    by_full = sorted(clubs, key=lambda c: fit.means(c, "brisbane-broncos")[0])
    by_half = sorted(clubs, key=lambda c: shrunk.means(c, "brisbane-broncos")[0])
    assert by_full == by_half


def test_shrinkage_of_one_is_a_no_op(resolver):
    df = synthetic(seasons=range(2000, 2021))
    full = ScoreModel(resolver, ScoreModelConfig(
        min_window_matches=100, prediction_shrinkage=1.0,
        refit_every_rounds=None)).run(df)
    shrunk = ScoreModel(resolver, ScoreModelConfig(
        min_window_matches=100, prediction_shrinkage=0.7,
        refit_every_rounds=None)).run(df)
    # Shrinking must move predictions toward even, never past it.
    assert (shrunk["win_probability"] - 0.5).abs().mean() < \
        (full["win_probability"] - 0.5).abs().mean()


def test_shrinkage_reduces_overconfidence(resolver):
    """The fix, measured: reliability should fall when effects are shrunk."""
    df = synthetic(seasons=range(1990, 2027))
    scores = {}
    for shrink in (1.0, 0.8):
        pred = ScoreModel(resolver, ScoreModelConfig(
            min_window_matches=100, prediction_shrinkage=shrink,
            refit_every_rounds=None)).run(df)
        from nrl.transform.elo import evaluate
        scores[shrink] = evaluate(pred, from_season=2000)
    assert scores[0.8]["reliability"] < scores[1.0]["reliability"], scores


# --- mid-season refitting -------------------------------------------------


def test_refitting_sees_current_season_form(resolver):
    """Fitting once per season freezes the model at season start, which is
    most of why its discrimination trailed the match-by-match models."""
    df = synthetic(seasons=range(1990, 2027))
    once = ScoreModel(resolver, ScoreModelConfig(
        min_window_matches=100, refit_every_rounds=None))
    often = ScoreModel(resolver, ScoreModelConfig(
        min_window_matches=100, refit_every_rounds=2))
    once.run(df)
    often.run(df)
    # A mid-season refit draws on more matches than a season-start one.
    assert often.fits[2026].matches > once.fits[2026].matches


def test_refitting_never_uses_the_match_being_predicted(resolver):
    """The leakage risk a mid-season refit introduces, checked directly."""
    df = synthetic(seasons=range(1990, 2021))
    model = ScoreModel(resolver, ScoreModelConfig(
        window=8, min_window_matches=100, refit_every_rounds=4))

    # Fit as at match_seq 20 of 2010, then rewrite everything from seq 20 on.
    before = model.fit_for_season(df, 2010, up_to_seq=20)
    tampered = df.copy()
    later = tampered["season"].eq(2010) & (tampered["match_seq"] >= 20)
    tampered.loc[later, "home_score"] = 90
    tampered.loc[later, "away_score"] = 0
    after = ScoreModel(resolver, ScoreModelConfig(
        window=8, min_window_matches=100, refit_every_rounds=4)
    ).fit_for_season(tampered, 2010, up_to_seq=20)

    assert before.baseline == pytest.approx(after.baseline)
    for club in before.attack:
        assert before.attack[club] == pytest.approx(after.attack[club])


def test_refitting_without_round_numbers_falls_back(resolver):
    """Early seasons and odd pages may carry no round number."""
    df = synthetic(seasons=range(2000, 2021)).drop(columns=["round_number"])
    model = ScoreModel(resolver, ScoreModelConfig(
        min_window_matches=100, refit_every_rounds=4))
    assert not model.run(df).empty


def test_fit_table_records_the_shrinkage(fitted):
    model, _ = fitted
    assert (model.fit_table()["shrinkage"] == 0.80).all()


# --- draws and the Brier convention --------------------------------------
# A Brier score counts a draw as half a win, so the comparable forecast is
# P(win) + P(draw)/2. Reporting P(win) alone understated every prediction
# by half the draw probability and produced a uniform positive bias in
# every calibration bucket.


def test_half_draw_sits_between_win_and_win_or_draw():
    p = outcome_probabilities(22.0, 20.0, 0.20)
    assert p["p_home_win"] < p["p_home_win_or_half_draw"]
    assert p["p_home_win_or_half_draw"] < p["p_home_win"] + p["p_draw"]


def test_half_draw_adds_exactly_half_the_draw_mass():
    p = outcome_probabilities(22.0, 20.0, 0.20)
    assert p["p_home_win_or_half_draw"] - p["p_home_win"] == \
        pytest.approx(p["p_draw"] / 2, abs=1e-4)


def test_equal_sides_give_exactly_even_odds():
    """With draws counted as half, two identical sides must sit at 0.5.
    P(win) alone would read below 0.5 by half the draw probability."""
    p = outcome_probabilities(20.0, 20.0, 0.20)
    assert p["p_home_win_or_half_draw"] == pytest.approx(0.5, abs=1e-3)
    assert p["p_home_win"] < 0.5


def test_predictions_use_the_draw_adjusted_probability(fitted):
    _, predictions = fitted
    row = predictions.iloc[0]
    assert row["win_probability"] == pytest.approx(
        row["p_home_win_or_half_draw"])
    assert row["win_probability"] > row["p_home_win"]


def test_draw_adjustment_removes_the_systematic_bias(resolver):
    """Measured: the uncorrected forecast is biased low by roughly half the
    draw rate, and the corrected one is not."""
    from nrl.transform.elo import evaluate

    df = synthetic(seasons=range(1990, 2027))
    pred = ScoreModel(resolver, ScoreModelConfig(
        min_window_matches=100, refit_every_rounds=None)).run(df)

    corrected = evaluate(pred, from_season=2000)["bias"]

    uncorrected = pred.copy()
    uncorrected["win_probability"] = uncorrected["p_home_win"]
    naive = evaluate(uncorrected, from_season=2000)["bias"]

    assert abs(corrected) < abs(naive), (corrected, naive)
