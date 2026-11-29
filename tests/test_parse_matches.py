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
