"""Parser tests against a fixture built from real RLP markup.

Run with: pytest

When RLP changes their HTML these fail locally, instead of the Tuesday
scheduled job silently writing empty tables.
"""

from datetime import date
from pathlib import Path

import pytest

from nrl.parse import parse_season_results

FIXTURE = Path(__file__).parent / "fixtures" / "results_sample.html"


@pytest.fixture(scope="module")
def matches():
    return parse_season_results(FIXTURE.read_text(encoding="utf-8"), 1994, "nswrl-1994")


def test_finds_all_match_rows(matches):
    assert len(matches) == 5
    assert [m.match_id for m in matches] == [6547, 6548, 6549, 6560, 6727]


def test_first_match_fields(matches):
    m = matches[0]
    assert m.match_date == date(1994, 3, 11)
    assert (m.home_team, m.home_score) == ("Eastern Suburbs", 18)
    assert (m.away_team, m.away_score) == ("St George", 24)
    assert (m.venue_id, m.venue_name) == (1, "SFS")
    assert (m.referee_id, m.referee_name) == (42098, "G. McCallum")
    assert m.attendance == 18210
    assert m.home_team_slug == "easts"


def test_month_carries_forward(matches):
    """RLP prints the month only when it changes: '12' inherits March."""
    assert matches[1].match_date == date(1994, 3, 12)
    assert matches[2].match_date == date(1994, 3, 13)


def test_new_month_resets_carry(matches):
    assert matches[3].match_date == date(1994, 4, 1)


def test_empty_marker_becomes_none(matches):
    assert matches[2].attendance is None
    assert matches[2].home_score == 18 and matches[2].away_score == 18


def test_round_state_tracking(matches):
    assert [m.round_number for m in matches] == [1, 1, 1, 2, None]
    assert matches[4].round_label == "Grand Final"


def test_competition_name_is_stable(matches):
    """Header form wins over the short row form, so it never alternates."""
    assert {m.competition_name for m in matches} == {"1994 NSWRL Winfield Cup"}
    assert {m.competition_id for m in matches} == {128}


def test_missing_table_raises():
    with pytest.raises(ValueError):
        parse_season_results("<html><body>nope</body></html>", 1994, "nswrl-1994")


# --- 1997 Super League: a layout variant -----------------------------------
# That season's page is `table.list.is`: team cells carry no class, referees
# link to /officials/, there is no competition column, and month headers are
# interleaved with round headers.

SL_FIXTURE = Path(__file__).parent / "fixtures" / "results_superleague_1997.html"


@pytest.fixture(scope="module")
def sl_matches():
    return parse_season_results(
        SL_FIXTURE.read_text(encoding="utf-8"), 1997, "super-league-1997")


def test_superleague_finds_matches_without_td_team(sl_matches):
    assert len(sl_matches) == 4
    assert [m.match_id for m in sl_matches] == [776, 258, 300, 900]


def test_superleague_teams_and_scores(sl_matches):
    m = sl_matches[0]
    assert (m.home_team, m.home_score) == ("Brisbane Broncos", 14)
    assert (m.away_team, m.away_score) == ("Auckland Warriors", 2)
    assert m.home_team_slug == "brisbane-broncos"
    assert m.away_team_slug == "auckland"
    assert m.attendance == 42361


def test_superleague_officials_link_read_as_referee(sl_matches):
    assert sl_matches[0].referee_id == 42077
    assert sl_matches[0].referee_name == "B. Harrigan"


def test_month_header_is_not_a_round_label(sl_matches):
    """'April 1997' is a date separator; the round must stay Round 1."""
    assert [m.round_label for m in sl_matches] == [
        "Round 1", "Round 1", "Round 1", "Grand Final"]
    assert not any(m.round_label and "1997" in m.round_label for m in sl_matches)


def test_month_header_does_not_break_date_carry(sl_matches):
    assert [str(m.match_date) for m in sl_matches] == [
        "1997-03-01", "1997-03-01", "1997-04-04", "1997-09-20"]


# --- match type classification ---------------------------------------------
# Season pages are not purely premiership: 1997's Super League page carries
# the World Club Challenge, and 1908 has a trial match.

@pytest.mark.parametrize("label,expected", [
    ("Round 1", "premiership"),
    ("Grand Final", "premiership"),
    ("Minor Prelim Semi", "premiership"),
    ("World Club Challenge- Round 1", "world_club_challenge"),
    ("World Club Challenge- Grand Final", "world_club_challenge"),
    ("Cumberland Trial Match", "trial"),
    (None, "premiership"),
])
def test_classify_match_type(label, expected):
    from nrl.parse.matches import classify_match_type
    assert classify_match_type(label) == expected


def test_premiership_is_the_default(sl_matches):
    """Unrecognised labels must not be silently excluded."""
    assert all(m.match_type == "premiership" for m in sl_matches)
