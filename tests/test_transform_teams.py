"""Club resolution tests.

Run against the project's real reference tables, so a change to the curated
CSVs that breaks an assumption shows up here.
"""

import pytest

from nrl.transform import ClubResolver, UnknownSlug

REF = "reference"


@pytest.fixture(scope="module")
def r():
    from pathlib import Path
    return ClubResolver.load(Path(REF))


# --- basic mapping --------------------------------------------------------


def test_every_slug_resolves_to_a_known_club(r):
    for slug, club_id in r.slug_map.items():
        assert club_id in r.clubs, f"{slug} -> missing club {club_id}"


def test_unknown_slug_raises_rather_than_guessing(r):
    with pytest.raises(UnknownSlug):
        r.club_id("not-a-real-club-2099")


# --- the many-slugs-one-club problem --------------------------------------


def test_bulldogs_six_slugs_collapse_to_one_club(r):
    slugs = ["canterbury", "canterbury-bankstown", "sydney-bulldogs",
             "canterbury-bulldogs", "bulldogs", "canterbury-bankstown-bulldogs"]
    assert {r.club_id(s) for s in slugs} == {"canterbury-bankstown"}


def test_roosters_four_slugs_collapse_to_one_club(r):
    slugs = ["eastern-suburbs", "easts", "sydney-city", "sydney-roosters"]
    assert {r.club_id(s) for s in slugs} == {"eastern-suburbs"}


def test_warriors_rename_chain(r):
    slugs = ["auckland", "new-zealand-warriors", "warriors"]
    assert {r.club_id(s) for s in slugs} == {"warriors"}


def test_perth_reds_is_the_western_reds(r):
    assert r.club_id("perth-reds") == r.club_id("western-reds")


def test_early_newcastle_is_not_the_knights(r):
    """Different clubs 80 years apart; merging them would be wrong."""
    assert r.club_id("newcastle") != r.club_id("newcastle-knights")


def test_two_gold_coast_franchises_stay_separate(r):
    assert r.club_id("gold-coast-chargers") != r.club_id("gold-coast-titans")


# --- heritage roll-up -----------------------------------------------------


def test_dragons_inherit_st_george(r):
    """Decided: St George Illawarra is treated as a continuation."""
    assert r.heritage_id("st-george") == "st-george-illawarra"
    assert r.heritage_id("illawarra") == "st-george-illawarra"


def test_wests_tigers_inherits_nothing(r):
    """Decided: a new club. Balmain's record stays with Balmain."""
    assert r.heritage_id("balmain") == "balmain"
    assert r.heritage_id("western-suburbs") == "western-suburbs"
    assert r.predecessors("wests-tigers") == set()


def test_northern_eagles_is_a_separate_entity(r):
    assert r.heritage_id("manly-warringah") == "manly-warringah"
    assert r.heritage_id("northern-eagles") == "northern-eagles"


def test_perth_bears_does_not_inherit_north_sydney(r):
    assert r.heritage_id("north-sydney") == "north-sydney"
    assert r.predecessors("perth-bears") == set()


def test_dragons_predecessors(r):
    assert r.predecessors("st-george-illawarra") == {"st-george", "illawarra"}


def test_roll_up_changes_attribution(r):
    """A 1994 St George match was played by St George, but counts to the
    Dragons' all-time record."""
    assert r.resolve("st-george-dragons") == "st-george"
    assert r.resolve("st-george-dragons", roll_up=True) == "st-george-illawarra"


def test_roll_up_is_idempotent(r):
    for club_id in r.clubs:
        assert r.heritage_id(r.heritage_id(club_id)) == r.heritage_id(club_id)


def test_clubs_without_lineage_are_their_own_heritage(r):
    for club_id in ("parramatta", "penrith", "melbourne", "dolphins"):
        assert r.heritage_id(club_id) == club_id


# --- helpers --------------------------------------------------------------


def test_slugs_for_round_trips(r):
    for slug, club_id in r.slug_map.items():
        assert slug in r.slugs_for(club_id)


def test_unmapped_reports_only_the_missing(r):
    assert r.unmapped(["penrith-panthers", "ghost-club", None]) == ["ghost-club"]
