"""Dashboard query tests.

Run against a small synthetic warehouse built from the real transform
pipeline, so the SQL is exercised against the same column names and types
the app will see -- not against hand-written fixtures that could drift from
what the pipeline actually produces.
"""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from nrl import queries as q
from nrl.fetch.crawl import SeasonRef
from nrl.parse.matches import Match
from nrl.transform import (
    AttackDefenceModel,
    ClubResolver,
    EloConfig,
    EloModel,
    ScoreModel,
    ScoreModelConfig,
    build_all,
    build_elo_season,
    build_home_advantage_table,
    write_parquet,
)
from pathlib import Path

SLUGS = ["penrith-panthers", "parramatta-eels", "melbourne",
         "brisbane-broncos", "canberra-raiders", "cronulla",
         "south-sydney-rabbitohs", "st-george-illawarra-dragons"]


@pytest.fixture(scope="module")
def warehouse(tmp_path_factory):
    """A real silver warehouse, built small."""
    rng = np.random.default_rng(21)
    resolver = ClubResolver.load(Path("reference"))
    out = tmp_path_factory.mktemp("silver")

    strength = {s: rng.normal(0, 6) for s in SLUGS}
    matches, refs, mid = [], {}, 1

    for season in range(1990, 2027):
        slug = f"nrl-{season}"
        refs[slug] = SeasonRef(slug=slug, year=season, prefix="nrl",
                               title=f"{season} NRL Premiership")
        for rnd in range(1, 8):
            pairs = (list(zip(SLUGS[::2], SLUGS[1::2])) if rnd % 2
                     else list(zip(SLUGS[1::2], SLUGS[::2])))
            for home, away in pairs:
                edge = strength[home] - strength[away]
                matches.append(Match(
                    match_id=mid, season=season, season_slug=slug,
                    round_label=f"Round {rnd}", round_number=rnd,
                    match_date=dt.date(season, 3, 1) + dt.timedelta(days=7 * rnd),
                    home_team=home, home_team_slug=home,
                    home_score=max(0, int(rng.normal(20 + edge + 2, 9))),
                    away_team=away, away_team_slug=away,
                    away_score=max(0, int(rng.normal(20 - edge - 2, 9))),
                    venue_id=1 + SLUGS.index(home),
                    venue_name=f"Ground {SLUGS.index(home)}",
                    attendance=int(rng.normal(15_000, 3_000)),
                    referee_id=42077, match_type="premiership"))
                mid += 1
        # A grand final, at a neutral venue as they always are.
        matches.append(Match(
            match_id=mid, season=season, season_slug=slug,
            round_label="Grand Final", round_number=None,
            match_date=dt.date(season, 10, 1),
            home_team=SLUGS[0], home_team_slug=SLUGS[0], home_score=20,
            away_team=SLUGS[1], away_team_slug=SLUGS[1], away_score=14,
            venue_id=99, venue_name="Neutral Stadium", attendance=80_000,
            referee_id=42077, match_type="premiership"))
        mid += 1

    tables = build_all(matches, resolver, refs, future_from=2100)
    write_parquet(tables, out)

    elo = EloModel(resolver, EloConfig()).run(tables["fct_match"])
    elo.to_parquet(out / "fct_elo.parquet", index=False)
    build_elo_season(elo).to_parquet(out / "fct_elo_season.parquet", index=False)
    AttackDefenceModel(resolver).run(tables["fct_match"]).to_parquet(
        out / "fct_attack_defence.parquet", index=False)
    ScoreModel(resolver, ScoreModelConfig(window=5, min_window_matches=50)
               ).run(tables["fct_match"]).to_parquet(
        out / "fct_score_model.parquet", index=False)
    build_home_advantage_table(tables["fct_match"]).to_parquet(
        out / "dim_home_advantage.parquet", index=False)
    return out


@pytest.fixture(scope="module")
def con(warehouse):
    return q.connect(warehouse)


# --- connection -----------------------------------------------------------


def test_connects_without_the_duckdb_file(warehouse):
    """The app must not depend on data/gold/nrl.duckdb: that file stores
    views over ABSOLUTE parquet paths, which break wherever the repo is
    checked out somewhere else -- a deployed app, for one."""
    assert not (warehouse / "nrl.duckdb").exists()
    assert len(q.available_views(q.connect(warehouse))) > 5


def test_missing_warehouse_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        q.connect(tmp_path)


def test_absent_tables_are_skipped(warehouse, tmp_path):
    """A partly built warehouse should still open."""
    import shutil
    partial = tmp_path / "partial"
    partial.mkdir()
    for name in ("fct_match", "fct_team_match", "dim_club", "dim_season"):
        shutil.copy(warehouse / f"{name}.parquet", partial)
    views = q.available_views(q.connect(partial))
    assert "fct_match" in views
    assert "fct_elo" not in views


# --- reference ------------------------------------------------------------


def test_seasons_are_newest_first(con):
    seasons = q.seasons(con)
    assert len(seasons) == 37
    assert seasons["year"].is_monotonic_decreasing


def test_clubs_carry_career_totals(con):
    clubs = q.clubs(con)
    played = clubs[clubs["matches"] > 0]
    assert len(played) == len(SLUGS)
    assert (played["wins"] + played["draws"] + played["losses"]
            == played["matches"]).all()


def test_active_only_filter(con):
    assert len(q.clubs(con, active_only=True)) < len(q.clubs(con))


# --- ladder ---------------------------------------------------------------


def test_ladder_excludes_finals(con):
    """A grand final decides the premiership, not the ladder."""
    ladder = q.ladder(con, 2026)
    # Seven rounds of four matches: every club plays seven, not eight.
    assert (ladder["played"] == 7).all()


def test_ladder_points_add_up(con):
    ladder = q.ladder(con, 2026)
    assert (ladder["competition_points"]
            == ladder["wins"] * 2 + ladder["draws"]).all()


def test_ladder_is_sorted_by_points_then_differential(con):
    ladder = q.ladder(con, 2026)
    ordering = ladder[["competition_points", "differential"]].to_numpy()
    for i in range(len(ordering) - 1):
        assert tuple(ordering[i]) >= tuple(ordering[i + 1])


def test_ladder_points_scale_is_configurable(con):
    """Competition points have not always been 2-1-0, so the scale is an
    argument rather than a stored column."""
    modern = q.ladder(con, 2026)
    three = q.ladder(con, 2026, points_per_win=3, points_per_draw=1)
    assert (three["competition_points"]
            == three["wins"] * 3 + three["draws"]).all()
    assert modern["competition_points"].sum() < three["competition_points"].sum()


def test_ladder_can_be_rewound_to_a_round(con):
    """What a season explorer is for: the table as it stood at the time."""
    early = q.ladder(con, 2026, up_to_round=3)
    full = q.ladder(con, 2026)
    assert (early["played"] == 3).all()
    assert early["competition_points"].sum() < full["competition_points"].sum()


def test_ladder_differential_is_consistent(con):
    ladder = q.ladder(con, 2026)
    assert (ladder["differential"]
            == ladder["points_for"] - ladder["points_against"]).all()


# --- results and form ----------------------------------------------------


def test_season_results_are_chronological(con):
    results = q.season_results(con, 2026)
    dates = results["match_date"].dropna()
    assert dates.is_monotonic_increasing


def test_season_results_include_the_finals(con):
    results = q.season_results(con, 2026)
    assert results["is_finals"].any()
    assert (results["finals_stage"] == "grand_final").any()


def test_recent_form_string_length(con):
    form = q.recent_form(con, 2026, last_n=5)
    assert form["form"].str.len().le(5).all()
    assert form["form"].str.fullmatch(r"[WDL]+").all()


def test_recent_form_respects_the_window(con):
    assert q.recent_form(con, 2026, 3)["form"].str.len().max() == 3


# --- club and head to head -----------------------------------------------


def test_club_seasons_cover_every_year(con):
    seasons = q.club_seasons(con, "penrith")
    assert len(seasons) == 37
    assert seasons["season"].is_monotonic_increasing


def test_club_win_pct_is_consistent(con):
    seasons = q.club_seasons(con, "penrith")
    computed = (100 * seasons["wins"] / seasons["played"]).round(1)
    assert np.allclose(seasons["win_pct"], computed, atol=0.2)


def test_head_to_head_finds_both_directions(con):
    meetings = q.head_to_head(con, "penrith", "parramatta")
    assert (meetings["home"] == "Penrith").any()
    assert (meetings["away"] == "Penrith").any()


def test_head_to_head_summary_adds_up(con):
    summary = q.head_to_head_summary(con, "penrith", "parramatta").iloc[0]
    assert summary["a_wins"] + summary["b_wins"] + summary["draws"] == \
        summary["played"]


def test_head_to_head_is_symmetric(con):
    forward = q.head_to_head_summary(con, "penrith", "melbourne").iloc[0]
    reverse = q.head_to_head_summary(con, "melbourne", "penrith").iloc[0]
    assert forward["played"] == reverse["played"]
    assert forward["a_wins"] == reverse["b_wins"]


# --- ratings --------------------------------------------------------------


def test_rating_timeline_one_point_per_season(con):
    timeline = q.rating_timeline(con, ["penrith", "melbourne"], "elo")
    assert len(timeline) == timeline.groupby("club_id")["season"].nunique().sum()


@pytest.mark.parametrize("model", ["elo", "attack_defence"])
def test_peak_ratings_available_for_each_model(con, model):
    peaks = q.peak_ratings(con, model, top=5)
    assert len(peaks) == 5
    assert peaks["peak_rating"].is_monotonic_decreasing


def test_unknown_model_raises(con):
    with pytest.raises(ValueError):
        q.peak_ratings(con, "crystal_ball")


def test_biggest_upsets_are_wins(con):
    upsets = q.biggest_upsets(con, top=10)
    assert (upsets["margin"] > 0).all()
    assert upsets["win_pct"].is_monotonic_increasing


# --- model comparison ----------------------------------------------------


def test_model_predictions_join_on_match(con):
    """Like-for-like: the same matches scored by each model, not three
    separately scored populations."""
    joined = q.model_predictions(con, from_season=2020)
    assert "elo" in joined.columns
    assert "attack_defence" in joined.columns
    assert joined["match_id"].is_unique
    for column in ("elo", "attack_defence"):
        assert joined[column].between(0, 1).all()


def test_season_predictability_has_skill(con):
    table = q.season_predictability(con)
    assert len(table) > 30
    assert table["skill"].notna().any()
    assert (table["brier"] > 0).all()


def test_home_advantage_separates_implied_from_used(con):
    """Two different quantities, and conflating them was a real bug."""
    table = q.home_advantage_history(con)
    assert {"implied", "used"} <= set(table.columns)
    assert not table["implied"].equals(table["used"])


# --- records -------------------------------------------------------------


def test_records_returns_titled_tables(con):
    tables = q.records(con, top=5)
    assert "Biggest winning margins" in tables
    assert all(len(df) <= 5 for df in tables.values())
    assert all(not df.empty for df in tables.values())


def test_biggest_margins_are_sorted(con):
    margins = q.records(con, top=10)["Biggest winning margins"]["margin"]
    assert margins.is_monotonic_decreasing


def test_grand_final_counts_do_not_exceed_appearances(con):
    gf = q.records(con, top=10)["Most grand finals won"]
    assert (gf["won"] <= gf["appearances"]).all()
