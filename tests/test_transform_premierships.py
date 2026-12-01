"""Honour roll tests.

The distinction under test: a grand final won is a match result, and a
premiership held is a separate fact. Melbourne won the 2007 and 2009 grand
finals and hold neither title, so any leaderboard built on match results
credits them with two premierships they do not have.
"""

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from nrl.fetch.crawl import SeasonRef
from nrl.parse.matches import Match
from nrl.transform import (
    ClubResolver,
    build_all,
    build_premierships,
    honour_roll,
    load_overrides,
    regular_season_ladder,
)

CLUBS = ["penrith-panthers", "melbourne", "parramatta-eels",
         "manly-warringah-sea-eagles"]
REF = Path("reference")


@pytest.fixture(scope="module")
def resolver():
    return ClubResolver.load(REF)


def season_matches(season, grand_final_winner, mid_start, *,
                   ladder_leader="parramatta-eels", with_finals=True,
                   stage="Grand Final", drawn=False):
    """Four rounds with an unambiguous ladder, plus an optional decider.

    The leader wins every match 50-0 and the other two clubs each round draw,
    so the top of the ladder is decided on points and never falls through to
    a tiebreak. Two of these fixtures previously tied at 4-0 and the minor
    premier was whichever club pandas happened to sort first.
    """
    slug = f"nrl-{season}"
    others = [c for c in CLUBS if c != ladder_leader]
    matches, mid = [], mid_start

    for rnd in range(1, 5):
        opponent = others[(rnd - 1) % len(others)]
        rest = [c for c in others if c != opponent]
        date = dt.date(season, 3, 1) + dt.timedelta(days=7 * rnd)
        for home, away, hs, aw in (
            (ladder_leader, opponent, 50, 0),
            (rest[0], rest[1], 10, 10),          # a draw, so nobody catches up
        ):
            matches.append(Match(
                match_id=mid, season=season, season_slug=slug,
                round_label=f"Round {rnd}", round_number=rnd,
                match_date=date,
                home_team=home, home_team_slug=home, home_score=hs,
                away_team=away, away_team_slug=away, away_score=aw,
                venue_id=1, venue_name="Ground", attendance=10_000,
                referee_id=1, match_type="premiership"))
            mid += 1

    if with_finals:
        loser = next(c for c in CLUBS if c != grand_final_winner)
        score = (20, 20) if drawn else (20, 14)
        matches.append(Match(
            match_id=mid, season=season, season_slug=slug,
            round_label=stage, round_number=None,
            match_date=dt.date(season, 10, 1),
            home_team=grand_final_winner, home_team_slug=grand_final_winner,
            home_score=score[0], away_team=loser, away_team_slug=loser,
            away_score=score[1], venue_id=99, venue_name="Neutral",
            attendance=80_000, referee_id=1, match_type="premiership"))
        mid += 1

    ref = SeasonRef(slug=slug, year=season, prefix="nrl", title=str(season))
    return matches, {slug: ref}, mid


def build(specs, resolver):
    matches, refs, mid = [], {}, 1
    for spec in specs:
        block, ref, mid = season_matches(mid_start=mid, **spec)
        matches += block
        refs.update(ref)
    tables = build_all(matches, resolver, refs, future_from=2100)
    return tables, refs


# --- the Melbourne case ---------------------------------------------------


@pytest.fixture(scope="module")
def stripped(resolver):
    tables, refs = build([
        {"season": 2006, "grand_final_winner": "penrith-panthers"},
        {"season": 2007, "grand_final_winner": "melbourne"},
        {"season": 2008, "grand_final_winner": "manly-warringah-sea-eagles"},
        {"season": 2009, "grand_final_winner": "melbourne"},
    ], resolver)
    roll = build_premierships(tables["fct_match"], tables["fct_team_match"],
                              refs, REF)
    return roll, honour_roll(roll, resolver.clubs)


def test_stripped_season_has_no_premier(stripped):
    roll, _ = stripped
    for season in (2007, 2009):
        row = roll[roll["season"].eq(season)].iloc[0]
        assert pd.isna(row["premier_club_id"]), season
        assert row["status"] == "stripped"


def test_stripped_season_still_records_who_won_the_match(stripped):
    """The match result is a fact and the source records it."""
    roll, _ = stripped
    for season in (2007, 2009):
        row = roll[roll["season"].eq(season)].iloc[0]
        assert row["derived_premier_club_id"] == "melbourne"


def test_unaffected_seasons_derive_normally(stripped):
    roll, _ = stripped
    row = roll[roll["season"].eq(2006)].iloc[0]
    assert row["premier_club_id"] == "penrith"
    assert row["status"] == "awarded"


def test_honour_roll_separates_titles_from_wins(stripped):
    _, roll = stripped
    melbourne = roll[roll["club_id"].eq("melbourne")].iloc[0]
    assert melbourne["premierships"] == 0
    assert melbourne["grand_finals_won"] == 2
    assert melbourne["titles_stripped"] == 2


def test_club_with_stripped_titles_still_appears(stripped):
    """Dropping them would hide the distinction entirely."""
    _, roll = stripped
    assert "melbourne" in set(roll["club_id"])


def test_overrides_are_loaded_from_reference():
    overrides = load_overrides(REF)
    assert "nrl-2007" in overrides
    assert overrides["nrl-2007"].premier_club_id is None
    assert overrides["nrl-2007"].status == "stripped"


# --- derivation rules -----------------------------------------------------


def test_season_without_finals_is_won_by_the_minor_premier(resolver):
    """Several early seasons had no finals series at all."""
    tables, refs = build([
        {"season": 1920, "grand_final_winner": None, "with_finals": False,
         "ladder_leader": "penrith-panthers"},
    ], resolver)
    roll = build_premierships(tables["fct_match"], tables["fct_team_match"],
                              refs, REF)
    row = roll.iloc[0]
    assert row["decided_by"] == "minor_premiership"
    assert row["premier_club_id"] == row["minor_premier_club_id"] == "penrith"


def test_a_bare_final_can_decide_a_season(resolver):
    """Pre-1954 some seasons were decided by a match labelled 'Final'."""
    tables, refs = build([
        {"season": 1930, "grand_final_winner": "penrith-panthers",
         "stage": "Final"},
    ], resolver)
    roll = build_premierships(tables["fct_match"], tables["fct_team_match"],
                              refs, REF)
    assert roll.iloc[0]["decided_by"] == "final"
    assert roll.iloc[0]["premier_club_id"] == "penrith"


def test_a_drawn_decider_falls_back_to_the_minor_premier(resolver):
    """1910: Newtown and South Sydney drew the final 4-4, there was no
    replay, and Newtown took the title as minor premier. A drawn match
    awards nothing, so authority falls back to the ladder."""
    tables, refs = build([
        {"season": 1945, "grand_final_winner": "penrith-panthers",
         "ladder_leader": "melbourne", "drawn": True},
    ], resolver)
    roll = build_premierships(tables["fct_match"], tables["fct_team_match"],
                              refs, REF)
    row = roll.iloc[0]
    assert row["decided_by"] == "minor_premiership_after_draw"
    assert row["derived_premier_club_id"] == "melbourne"
    assert row["minor_premier_club_id"] == "melbourne"


def test_a_challenge_decides_ahead_of_the_final(resolver):
    """The whole point of the stage: the final's winner is not the premier
    when a challenge followed it."""
    tables, refs = build([
        {"season": 1948, "grand_final_winner": "penrith-panthers",
         "stage": "Final", "ladder_leader": "melbourne"},
    ], resolver)
    fct_match = tables["fct_match"]
    # Append the challenge, won by the other club, after the final.
    challenge = fct_match.iloc[[-1]].copy()
    challenge["match_id"] = 90_001
    challenge["round_label"] = "Grand Final Chall."
    challenge["finals_stage"] = "challenge_final"
    challenge["match_seq"] = fct_match["match_seq"].max() + 1
    challenge["home_club_id"] = "melbourne"
    challenge["away_club_id"] = "penrith"
    challenge["winner_club_id"] = "melbourne"
    combined = pd.concat([fct_match, challenge], ignore_index=True)
    roll = build_premierships(combined, tables["fct_team_match"], refs, REF)
    row = roll.iloc[0]
    assert row["decided_by"] == "challenge_final"
    assert row["premier_club_id"] == "melbourne"


def test_the_fixture_ladder_has_no_tie_at_the_top(resolver):
    """Guards the fixture itself: a tied top would make the minor-premier
    tests pass or fail on pandas' sort order rather than on the rule."""
    tables, refs = build([
        {"season": 2015, "grand_final_winner": "penrith-panthers",
         "ladder_leader": "melbourne"},
    ], resolver)
    ladder = regular_season_ladder(tables["fct_team_match"], "nrl-2015")
    assert (ladder.iloc[0]["competition_points"]
            > ladder.iloc[1]["competition_points"])


def test_minor_premier_is_the_ladder_leader(resolver):
    tables, refs = build([
        {"season": 2015, "grand_final_winner": "penrith-panthers",
         "ladder_leader": "melbourne"},
    ], resolver)
    roll = build_premierships(tables["fct_match"], tables["fct_team_match"],
                              refs, REF)
    assert roll.iloc[0]["minor_premier_club_id"] == "melbourne"


def test_premier_from_outside_the_top_spot_is_flagged(resolver):
    tables, refs = build([
        {"season": 2015, "grand_final_winner": "penrith-panthers",
         "ladder_leader": "melbourne"},
    ], resolver)
    roll = build_premierships(tables["fct_match"], tables["fct_team_match"],
                              refs, REF)
    assert not bool(roll.iloc[0]["premier_was_minor_premier"])


def test_finalists_are_listed(stripped):
    roll, _ = stripped
    row = roll[roll["season"].eq(2006)].iloc[0]
    assert row["finalist_count"] == 2
    assert "penrith" in row["finalists"]


# --- the ladder it rests on ----------------------------------------------


def test_ladder_excludes_finals(resolver):
    tables, refs = build([
        {"season": 2020, "grand_final_winner": "penrith-panthers"},
    ], resolver)
    ladder = regular_season_ladder(tables["fct_team_match"], "nrl-2020")
    assert (ladder["played"] == 4).all()


def test_ladder_is_ordered_by_points_then_differential(resolver):
    tables, refs = build([
        {"season": 2020, "grand_final_winner": "penrith-panthers"},
    ], resolver)
    ladder = regular_season_ladder(tables["fct_team_match"], "nrl-2020")
    ordering = ladder[["competition_points", "differential"]].to_numpy()
    for i in range(len(ordering) - 1):
        assert tuple(ordering[i]) >= tuple(ordering[i + 1])


def test_ladder_of_an_unknown_season_is_empty(resolver):
    tables, refs = build([
        {"season": 2020, "grand_final_winner": "penrith-panthers"},
    ], resolver)
    assert regular_season_ladder(tables["fct_team_match"], "nrl-1899").empty


# --- the mart ------------------------------------------------------------


def test_build_all_produces_the_honour_roll(resolver):
    tables, _ = build([
        {"season": 2007, "grand_final_winner": "melbourne"},
    ], resolver)
    assert "dim_premiership" in tables
    assert pd.isna(tables["dim_premiership"].iloc[0]["premier_club_id"])


def test_a_season_with_no_matches_played_has_no_premier(resolver):
    """A future season is a fixture list. Reporting it as decided on the
    ladder -- which is what happened to 2027 -- reads as a real result."""
    tables, refs = build([
        {"season": 2030, "grand_final_winner": "penrith-panthers",
         "with_finals": False},
    ], resolver)
    # Drop every result, leaving the fixtures.
    team_match = tables["fct_team_match"].copy()
    team_match["result_type"] = "scheduled"
    fct_match = tables["fct_match"].copy()
    fct_match["result_type"] = "scheduled"
    roll = build_premierships(fct_match, team_match, refs, REF)
    row = roll.iloc[0]
    assert row["decided_by"] == row["status"] == "not_played"
    assert pd.isna(row["premier_club_id"])
    assert pd.isna(row["minor_premier_club_id"])


def test_a_not_played_season_adds_nothing_to_the_honour_roll(resolver):
    tables, refs = build([
        {"season": 2030, "grand_final_winner": "penrith-panthers",
         "with_finals": False},
    ], resolver)
    team_match = tables["fct_team_match"].copy()
    team_match["result_type"] = "scheduled"
    fct_match = tables["fct_match"].copy()
    fct_match["result_type"] = "scheduled"
    roll = honour_roll(
        build_premierships(fct_match, team_match, refs, REF), resolver.clubs)
    assert roll.empty or roll["premierships"].sum() == 0
