"""Silver table tests.

Built on a small synthetic season so every expected value can be checked by
hand, including the awkward cases: a draw, a forfeit, a future fixture, and
a World Club Challenge match against an unmapped English club.
"""

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from nrl.fetch.crawl import SeasonRef
from nrl.parse.matches import Match
from nrl.transform import ClubResolver, UnknownSlug, build_all

REF_DIR = Path("reference")


def mk(mid, season, slug, home, away, hs, as_, *, rnd=1, label="Round 1",
       day=None, venue=1, vname="SFS", att=10_000, mt="premiership"):
    return Match(
        match_id=mid, season=season, season_slug=slug,
        round_label=label, round_number=rnd,
        match_date=day or dt.date(season, 3, 10),
        home_team=home, home_team_slug=home, home_score=hs,
        away_team=away, away_team_slug=away, away_score=as_,
        venue_id=venue, venue_name=vname, attendance=att,
        referee_id=42077, match_type=mt,
    )


@pytest.fixture(scope="module")
def resolver():
    return ClubResolver.load(REF_DIR)


@pytest.fixture(scope="module")
def matches():
    return [
        mk(1, 1994, "nswrl-1994", "st-george-dragons", "balmain-tigers", 24, 18),
        mk(2, 1994, "nswrl-1994", "canterbury-bankstown", "easts", 30, 30),
        mk(3, 1994, "nswrl-1994", "st-george-dragons", "canterbury-bankstown",
           12, 20, rnd=None, label="Grand Final", day=dt.date(1994, 9, 25)),
        mk(4, 1997, "super-league-1997", "brisbane-broncos", "wigan-warriors",
           22, 8, rnd=None, label="World Club Challenge- Round 1",
           mt="world_club_challenge"),
        mk(5, 2027, "nrl-2027", "penrith-panthers", "dolphins", None, None,
           day=dt.date(2027, 3, 4), att=None),
        mk(6, 1909, "nswrfl-1909", "south-sydney-rabbitohs", "glebe",
           None, None, day=dt.date(1909, 8, 1), att=None),
    ]


@pytest.fixture(scope="module")
def refs():
    return {s: SeasonRef(slug=s, year=y, prefix=p, title=t) for s, y, p, t in [
        ("nswrfl-1909", 1909, "nswrfl", "1909 NSWRFL"),
        ("nswrl-1994", 1994, "nswrl", "1994 NSWRL Winfield Cup"),
        ("arl-1997", 1997, "arl", "1997 ARL Optus Cup"),
        ("super-league-1997", 1997, "super-league", "1997 Super League"),
        ("nrl-2027", 2027, "nrl", "2027 NRL"),
    ]}


@pytest.fixture(scope="module")
def tables(matches, resolver, refs):
    return build_all(matches, resolver, refs, future_from=2027)


# --- the guard ------------------------------------------------------------


def test_unmapped_premiership_slug_refuses_to_build(matches, resolver, refs):
    bad = matches + [mk(99, 1994, "nswrl-1994", "ghost-club", "easts", 1, 2)]
    with pytest.raises(UnknownSlug):
        build_all(bad, resolver, refs, future_from=2027)


def test_unmapped_exhibition_opponent_is_allowed(tables):
    """English clubs are deliberately absent from the mapping table."""
    other = tables["fct_match_other"]
    assert len(other) == 1
    assert pd.isna(other.iloc[0]["away_club_id"])
    assert other.iloc[0]["away_team_slug"] == "wigan-warriors"


# --- fct_match ------------------------------------------------------------


def test_non_premiership_is_separated_not_dropped(tables):
    assert set(tables["fct_match"]["match_type"]) == {"premiership"}
    assert len(tables["fct_match"]) + len(tables["fct_match_other"]) == 6


def test_slug_resolves_to_club(tables):
    row = tables["fct_match"].set_index("match_id").loc[1]
    assert row["home_club_id"] == "st-george"
    assert row["away_club_id"] == "balmain"


def test_winner_and_margin(tables):
    m = tables["fct_match"].set_index("match_id")
    assert m.loc[1, "margin"] == 6
    assert m.loc[1, "winner_club_id"] == "st-george"
    assert m.loc[3, "margin"] == -8
    assert m.loc[3, "winner_club_id"] == "canterbury-bankstown"


def test_draw_has_no_winner(tables):
    row = tables["fct_match"].set_index("match_id").loc[2]
    assert row["is_draw"]
    assert pd.isna(row["winner_club_id"])
    assert row["margin"] == 0


def test_future_fixture_and_forfeit_are_distinguished(tables):
    m = tables["fct_match"].set_index("match_id")
    assert m.loc[5, "result_type"] == "scheduled"   # 2027 fixture
    assert m.loc[6, "result_type"] == "no_result"   # 1909 forfeit
    assert pd.isna(m.loc[5, "margin"]) and pd.isna(m.loc[6, "margin"])


def test_finals_flagged_by_absent_round_number(tables):
    m = tables["fct_match"].set_index("match_id")
    assert m.loc[3, "is_finals"]
    assert not m.loc[1, "is_finals"]


def test_match_seq_is_chronological_within_season(tables):
    season = tables["fct_match"].query("season == 1994").sort_values("match_seq")
    assert list(season["match_id"]) == [1, 2, 3]
    assert list(season["match_seq"]) == [1, 2, 3]


# --- fct_team_match -------------------------------------------------------


def test_two_rows_per_match(tables):
    assert len(tables["fct_team_match"]) == 2 * len(tables["fct_match"])


def test_team_rows_mirror_each_other(tables):
    pair = tables["fct_team_match"].query("match_id == 1").set_index("is_home")
    assert pair.loc[True, "points_for"] == pair.loc[False, "points_against"]
    assert pair.loc[True, "margin"] == -pair.loc[False, "margin"]
    assert {pair.loc[True, "result"], pair.loc[False, "result"]} == {"W", "L"}


def test_competition_points(tables):
    t = tables["fct_team_match"]
    assert t.query("result == 'W'")["competition_points"].eq(2).all()
    assert t.query("result == 'D'")["competition_points"].eq(1).all()
    assert t.query("result == 'L'")["competition_points"].eq(0).all()


def test_unplayed_matches_have_no_result(tables):
    unplayed = tables["fct_team_match"].query("result_type != 'played'")
    assert unplayed["result"].isna().all()
    assert unplayed["competition_points"].isna().all()


# --- dimensions -----------------------------------------------------------


def test_dim_club_covers_every_club(tables, resolver):
    assert len(tables["dim_club"]) == len(resolver.clubs)


def test_dim_club_counts_match_the_facts(tables):
    club = tables["dim_club"].set_index("club_id")
    assert club.loc["st-george", "matches"] == 2
    assert club.loc["st-george", "wins"] == 1
    assert club.loc["st-george", "losses"] == 1
    assert club.loc["canterbury-bankstown", "draws"] == 1


def test_dim_club_carries_heritage(tables):
    club = tables["dim_club"].set_index("club_id")
    assert club.loc["st-george", "heritage_club_id"] == "st-george-illawarra"
    assert club.loc["balmain", "heritage_club_id"] == "balmain"


def test_dim_club_records_slug_count(tables):
    club = tables["dim_club"].set_index("club_id")
    assert club.loc["canterbury-bankstown", "slug_count"] == 6


def test_dim_season_flags_the_1997_split(tables):
    season = tables["dim_season"].set_index("season_slug")
    assert season.loc["arl-1997", "is_split_season"]
    assert season.loc["super-league-1997", "is_split_season"]
    assert not season.loc["nswrl-1994", "is_split_season"]


def test_dim_season_counts(tables):
    row = tables["dim_season"].set_index("season_slug").loc["nswrl-1994"]
    assert row["matches"] == 3
    assert row["clubs"] == 4   # St George, Balmain, Canterbury, Easts
    assert row["finals_matches"] == 1


def test_dim_venue_keyed_on_id(tables):
    v = tables["dim_venue"].set_index("venue_id")
    assert v.loc[1, "venue_name"] == "SFS"
    assert v.loc[1, "matches"] == 6


# --- round trip -----------------------------------------------------------


def test_parquet_round_trip(tables, tmp_path):
    from nrl.transform import write_parquet
    paths = write_parquet(tables, tmp_path)
    assert len(paths) == len(tables)
    for path in paths:
        reloaded = pd.read_parquet(path)
        assert len(reloaded) == len(tables[path.stem])


def test_duckdb_views_queryable(tables, tmp_path):
    import duckdb
    from nrl.transform import build_duckdb, write_parquet

    write_parquet(tables, tmp_path / "silver")
    db = build_duckdb(tmp_path / "silver", tmp_path / "gold" / "nrl.duckdb")
    con = duckdb.connect(str(db))
    rows = con.execute(
        "SELECT count(*) FROM fct_team_match WHERE season = 1994").fetchone()[0]
    assert rows == 6
    con.close()


# --- double-header attendance ---------------------------------------------
# Two matches at one venue on one day share a single recorded crowd. RLP
# reports the same figure against both, so SUM(attendance) double-counts.


@pytest.fixture(scope="module")
def doubleheader(resolver, refs):
    day = dt.date(1999, 3, 6)
    matches = [
        mk(10, 1999, "nrl-1999", "parramatta-eels", "st-george-illawarra-dragons",
           20, 10, day=day, venue=13, vname="ANZ", att=104_583),
        mk(11, 1999, "nrl-1999", "manly-warringah-sea-eagles", "newcastle-knights",
           18, 12, day=day, venue=13, vname="ANZ", att=104_583),
        # Same crowd figure, different day -- not a double-header.
        mk(12, 1999, "nrl-1999", "penrith-panthers", "cronulla", 14, 8,
           day=dt.date(1999, 3, 13), venue=13, vname="ANZ", att=104_583),
    ]
    season_refs = dict(refs)
    season_refs["nrl-1999"] = SeasonRef(
        slug="nrl-1999", year=1999, prefix="nrl", title="1999 NRL")
    return build_all(matches, resolver, season_refs, future_from=2027)


def test_double_header_detected(doubleheader):
    m = doubleheader["fct_match"].set_index("match_id")
    assert m.loc[10, "attendance_shared_by"] == 2
    assert m.loc[11, "attendance_shared_by"] == 2


def test_same_crowd_on_another_day_is_not_shared(doubleheader):
    m = doubleheader["fct_match"].set_index("match_id")
    assert m.loc[12, "attendance_shared_by"] == 1


def test_attendance_share_splits_the_crowd(doubleheader):
    m = doubleheader["fct_match"].set_index("match_id")
    assert m.loc[10, "attendance_share"] == 52_292       # 104583 / 2, rounded
    assert m.loc[12, "attendance_share"] == 104_583


def test_season_total_does_not_double_count(doubleheader):
    row = doubleheader["dim_season"].set_index("season_slug").loc["nrl-1999"]
    # 104,583 once for the double-header, plus 104,583 for the single match.
    # Splitting an odd crowd rounds each half up, so allow a person or two.
    assert abs(row["total_attendance"] - 2 * 104_583) <= 2
    assert row["total_attendance"] != 104_583 * 3


def test_raw_attendance_is_preserved(doubleheader):
    """The venue figure stays available; only the share is apportioned."""
    m = doubleheader["fct_match"].set_index("match_id")
    assert m.loc[10, "attendance"] == 104_583
