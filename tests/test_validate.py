"""Validation gate tests.

Each check is exercised against a deliberately broken reference set, because
a check that cannot fail is not a check.
"""

import csv
from pathlib import Path

import pytest

from nrl.validate import Severity, exit_code, run_reference_checks
from nrl.validate.checks import (
    check_club_ids_resolve,
    check_dates_present,
    check_every_slug_is_mapped,
    check_lineage_is_acyclic,
    check_match_ids_unique,
    check_scores_present,
    check_season_coverage,
    check_teams_differ,
)


def write(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture
def ref(tmp_path):
    """A small, internally consistent reference set."""
    write(tmp_path / "clubs.csv",
          ["club_id", "club_name", "short_name", "status", "lineage_note"],
          [["balmain", "Balmain Tigers", "Balmain", "merged", ""],
           ["wests-tigers", "Wests Tigers", "Tigers", "active", ""]])
    write(tmp_path / "team_slug_map.csv",
          ["slug", "club_id", "confidence", "note"],
          [["balmain-tigers", "balmain", "certain", ""],
           ["wests-tigers", "wests-tigers", "certain", ""]])
    write(tmp_path / "club_lineage.csv",
          ["from_club_id", "to_club_id", "year", "relation",
           "inherits_history", "note"],
          [["balmain", "wests-tigers", "2000", "merged_into", "no", ""]])
    write(tmp_path / "team_slugs_observed.csv",
          ["slug", "first_year", "last_year", "seasons_span", "matches",
           "eras", "premiership_matches", "names_observed"],
          [["balmain-tigers", "1908", "1999", "92", "1662", "nswrfl", "1662", "Balmain(1662)"],
           ["wests-tigers", "2000", "2027", "28", "681", "nrl", "681", "Wests Tigers(681)"]])
    write(tmp_path / "non_premiership_slugs_observed.csv",
          ["slug", "first_year", "last_year", "matches", "match_types",
           "names_observed"], [])
    return tmp_path


class FakeMatch:
    def __init__(self, mid, season=2025, date="x", hs=10, as_=4,
                 home="a", away="b"):
        self.match_id = mid
        self.season = season
        self.match_date = date
        self.home_score = hs
        self.away_score = as_
        self.home_team_slug = home
        self.away_team_slug = away
        self.home_team = home
        self.away_team = away


# --- reference checks -----------------------------------------------------


def test_clean_reference_set_passes(ref):
    results = run_reference_checks(ref)
    assert all(r.passed for r in results), [str(r) for r in results if not r.passed]
    assert exit_code(results) == 0


def test_unmapped_slug_is_an_error(ref):
    """The failure this whole layer exists to catch."""
    with (ref / "team_slugs_observed.csv").open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(
            ["perth-reds", "1997", "1997", "1", "22", "super-league", "22", "Perth(22)"])
    result = check_every_slug_is_mapped(ref)
    assert not result.passed
    assert result.severity is Severity.ERROR
    assert any("perth-reds" in d for d in result.details)
    assert exit_code(run_reference_checks(ref)) == 1


def test_dangling_club_id_is_an_error(ref):
    with (ref / "team_slug_map.csv").open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(["ghost-club", "does-not-exist", "certain", ""])
    result = check_club_ids_resolve(ref)
    assert not result.passed
    assert result.severity is Severity.ERROR


def test_inheritance_cycle_is_an_error(ref):
    write(ref / "club_lineage.csv",
          ["from_club_id", "to_club_id", "year", "relation",
           "inherits_history", "note"],
          [["balmain", "wests-tigers", "2000", "merged_into", "yes", ""],
           ["wests-tigers", "balmain", "2001", "merged_into", "yes", ""]])
    assert not check_lineage_is_acyclic(ref).passed


def test_non_inheriting_loop_is_fine(ref):
    """Only inheriting edges can create a circular total."""
    write(ref / "club_lineage.csv",
          ["from_club_id", "to_club_id", "year", "relation",
           "inherits_history", "note"],
          [["balmain", "wests-tigers", "2000", "merged_into", "no", ""],
           ["wests-tigers", "balmain", "2001", "merged_into", "no", ""]])
    assert check_lineage_is_acyclic(ref).passed


def test_missing_observed_file_warns_rather_than_errors(tmp_path):
    result = check_every_slug_is_mapped(tmp_path)
    assert not result.passed
    assert result.severity is Severity.WARNING


# --- match checks ---------------------------------------------------------


def test_duplicate_match_ids_detected():
    assert not check_match_ids_unique([FakeMatch(1), FakeMatch(1)]).passed
    assert check_match_ids_unique([FakeMatch(1), FakeMatch(2)]).passed


def test_missing_date_detected():
    assert not check_dates_present([FakeMatch(1, date=None)]).passed


def test_future_season_scores_are_exempt():
    future = [FakeMatch(i, season=2027, hs=None, as_=None) for i in range(10)]
    assert check_scores_present(future, allow_missing_from_year=2027).passed
    assert not check_scores_present(future).passed


def test_club_cannot_play_itself():
    assert not check_teams_differ([FakeMatch(1, home="souths", away="souths")]).passed


def test_collapsed_season_count_detected():
    """A scraper that breaks usually returns far too little, not nothing."""
    assert not check_season_coverage([FakeMatch(1, season=2025)]).passed
    many = [FakeMatch(i, season=1908 + i) for i in range(110)]
    assert check_season_coverage(many).passed
