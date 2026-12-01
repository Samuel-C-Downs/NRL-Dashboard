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


# --- the honour roll ------------------------------------------------------


def test_premierships_covers_every_season(con):
    rows = q.premierships(con)
    assert len(rows) == 37
    assert rows["season"].is_monotonic_increasing


def test_premierships_names_the_clubs(con):
    """The query joins names so the page never has to map ids itself."""
    row = q.premierships(con, 2015).iloc[0]
    assert row["premier_club_name"]
    assert row["minor_premier_club_name"]


def test_stripped_season_has_a_winner_but_no_premier(con):
    """The reference overrides strip 2007 and 2009, and the fixture happens
    to have Penrith winning every grand final -- so those two seasons carry
    a derived winner and no held title."""
    for season in (2007, 2009):
        row = q.premierships(con, season).iloc[0]
        assert pd.isna(row["premier_club_id"]), season
        assert row["derived_premier_club_id"] == "penrith"
        assert row["status"] == "stripped"


def test_honour_roll_counts_held_titles_not_match_wins(con):
    roll = q.honour_roll(con)
    penrith = roll[roll["club_id"].eq("penrith")].iloc[0]
    assert penrith["grand_finals_won"] == 37
    assert penrith["premierships"] == 35
    assert penrith["titles_stripped"] == 2


def test_honour_roll_lists_title_seasons(con):
    roll = q.honour_roll(con)
    penrith = roll[roll["club_id"].eq("penrith")].iloc[0]
    seasons = penrith["title_seasons"].split(", ")
    assert len(seasons) == 35
    assert "2007" not in seasons          # stripped, so not a title held
    assert "2008" in seasons


def test_honour_roll_is_ordered_by_titles(con):
    roll = q.honour_roll(con)
    assert roll["premierships"].is_monotonic_decreasing


def test_honour_roll_includes_clubs_with_no_titles_but_a_claim(con):
    """A club that only ever topped the ladder still belongs on the page."""
    roll = q.honour_roll(con)
    titleless = roll[roll["premierships"].eq(0)]
    assert not titleless.empty
    # Each of them is on the page for a reason: a minor premiership, or a
    # grand final won and then stripped.
    assert ((titleless["minor_premierships"] > 0)
            | (titleless["grand_finals_won"] > 0)).all()


def test_honour_roll_roll_up_moves_titles_to_the_heir(con):
    """St George's titles should count toward the Dragons when rolled up.

    The fixture has no St George matches, so this checks the mechanism
    rather than the history: no club may lose titles under a roll-up, and
    the grand total must be preserved."""
    flat = q.honour_roll(con)
    rolled = q.honour_roll(con, roll_up=True)
    assert flat["premierships"].sum() == rolled["premierships"].sum()
    assert len(rolled) <= len(flat)


def test_season_honours_returns_markers_for_a_ladder(con):
    honours = q.season_honours(con, 2015)
    assert honours["premier"] == "penrith"
    assert honours["minor_premier"]
    assert honours["finalists"]
    assert honours["premier"] in honours["finalists"]


def test_season_honours_of_a_stripped_season_has_no_premier(con):
    honours = q.season_honours(con, 2007)
    assert honours["premier"] is None
    assert honours["derived_premier"] == "penrith"
    assert honours["status"] == "stripped"
    assert honours["note"]                      # the override explains why


def test_season_honours_of_an_unknown_season_is_empty(con):
    honours = q.season_honours(con, 1899)
    assert honours["premier"] is None
    assert honours["finalists"] == set()


# --- season progression ---------------------------------------------------


def test_progression_covers_every_club_and_round(con):
    prog = q.ladder_progression(con, 2015)
    assert prog["club_id"].nunique() == 8
    assert prog["round_number"].nunique() == 7
    assert len(prog) == 8 * 7


def test_progression_is_cumulative(con):
    """Competition points can only go up."""
    prog = q.ladder_progression(con, 2015)
    for club, block in prog.groupby("club_id"):
        series = block.sort_values("round_number")["competition_points"]
        assert series.is_monotonic_increasing, club


def test_progression_matches_the_final_ladder(con):
    """The last round of the progression has to agree with the ladder query,
    or the page shows two different seasons on two different tabs."""
    prog = q.ladder_progression(con, 2015)
    last = prog[prog["round_number"].eq(prog["round_number"].max())]
    ladder = q.ladder(con, 2015)
    merged = last.merge(ladder, on="club_id", suffixes=("_p", "_l"))
    assert len(merged) == len(ladder)
    assert (merged["competition_points_p"]
            == merged["competition_points_l"]).all()
    assert (merged["differential_p"] == merged["differential_l"]).all()


def test_progression_excludes_finals(con):
    """The fixture gives every club 7 regular rounds plus a grand final for
    two of them; the progression must stop at 7 matches played."""
    prog = q.ladder_progression(con, 2015)
    assert prog["played"].max() == 7


def test_a_club_with_a_bye_carries_its_total_forward(con):
    """Built on a club x round grid so a gap is a flat line, not a hole the
    chart interpolates across."""
    prog = q.ladder_progression(con, 2015)
    counts = prog.groupby("club_id")["round_number"].nunique()
    assert counts.nunique() == 1


def test_ladder_position_starts_at_one(con):
    prog = q.ladder_progression(con, 2015)
    for rnd, block in prog.groupby("round_number"):
        assert block["ladder_position"].min() == 1, rnd


def test_points_scale_changes_the_progression(con):
    two = q.ladder_progression(con, 2015, points_per_win=2)
    three = q.ladder_progression(con, 2015, points_per_win=3)
    assert (three["competition_points"].sum()
            > two["competition_points"].sum())


def test_progression_of_an_unknown_season_is_empty(con):
    assert q.ladder_progression(con, 1899).empty


# --- highlights -----------------------------------------------------------


def test_highlights_returns_one_row_per_metric(con):
    high = q.season_highlights(con, 2015)
    assert len(high) == len(set(high["metric"]))
    assert "Biggest blowout" in set(high["metric"])
    assert "Closest finish" in set(high["metric"])


def test_highlights_includes_the_upset_when_ratings_are_loaded(con):
    high = q.season_highlights(con, 2015)
    assert "Biggest upset" in set(high["metric"])


def test_the_blowout_really_is_the_biggest(con):
    high = q.season_highlights(con, 2015)
    results = q.season_results(con, 2015)
    blowout = high[high["metric"].eq("Biggest blowout")].iloc[0]
    assert blowout["abs_margin"] == results["margin"].abs().max()


def test_the_closest_finish_really_is_the_closest(con):
    high = q.season_highlights(con, 2015)
    results = q.season_results(con, 2015)
    closest = high[high["metric"].eq("Closest finish")].iloc[0]
    assert closest["abs_margin"] == results["margin"].abs().min()


def test_the_upset_was_won_by_the_underdog(con):
    """The winner has to be the club named first, or the tile reads as the
    favourite having been beaten by itself."""
    high = q.season_highlights(con, 2015)
    upset = high[high["metric"].eq("Biggest upset")].iloc[0]
    assert upset["home_score"] > upset["away_score"]
    assert upset["value"] < 50


def test_highlights_can_be_scoped_to_a_season_slug(con):
    """1997 ran two premierships, so every season query takes a slug. The
    upset tile reaches a ratings table that has no slug column of its own
    and has to separate them through the match -- this failed in the app
    while passing here, because the test never supplied one."""
    high = q.season_highlights(con, 2015, season_slug="nrl-2015")
    assert "Biggest upset" in set(high["metric"])
    assert len(high) == 5


def test_highlights_of_an_unknown_slug_are_empty(con):
    assert q.season_highlights(con, 2015, season_slug="arl-2015").empty


def test_highlights_can_be_scoped_to_a_round(con):
    high = q.season_highlights(con, 2015, round_number=3)
    assert not high.empty
    assert set(high["round_label"]) == {"Round 3"}


def test_highlights_of_an_empty_round_are_empty(con):
    assert q.season_highlights(con, 2015, round_number=99).empty


# --- predictions alongside results ----------------------------------------


def test_results_carry_no_prediction_by_default(con):
    assert "home_win_probability" not in q.season_results(con, 2015).columns


def test_results_can_carry_a_model(con):
    rows = q.season_results(con, 2015, model="elo")
    for col in ("home_win_probability", "model_favourite", "model_correct"):
        assert col in rows.columns
    assert rows["home_win_probability"].notna().any()


def test_an_unknown_model_is_refused(con):
    """Rather than silently returning a table with no prediction in it."""
    with pytest.raises(ValueError, match="unknown model"):
        q.season_results(con, 2015, model="crystal_ball")


def test_confidence_is_about_the_side_the_model_named(con):
    """Not about the home side. A 34% home win is 66% confidence in the
    away side, and showing the home number next to an away favourite means
    inverting it in your head on every other row."""
    rows = q.season_results(con, 2015, model="elo").dropna(
        subset=["home_win_probability"])
    assert (rows["model_confidence"] >= 0.5).all()
    for row in rows.itertuples(index=False):
        expected = max(row.home_win_probability,
                       1 - row.home_win_probability)
        assert abs(row.model_confidence - expected) < 1e-9


def test_the_favourite_is_the_side_over_fifty_percent(con):
    rows = q.season_results(con, 2015, model="elo").dropna(
        subset=["home_win_probability"])
    for row in rows.itertuples(index=False):
        expected = row.home if row.home_win_probability >= 0.5 else row.away
        assert row.model_favourite == expected


def test_model_correct_agrees_with_the_scoreline(con):
    rows = q.season_results(con, 2015, model="elo").dropna(
        subset=["model_correct"])
    assert not rows.empty
    for row in rows.itertuples(index=False):
        favoured_home = row.home_win_probability >= 0.5
        home_won = row.home_score > row.away_score
        assert bool(row.model_correct) == (favoured_home == home_won)


def test_a_draw_is_neither_right_nor_wrong(con):
    """The models are scored with a draw as half a win, so calling the
    prediction right or wrong here would contradict that."""
    rows = q.season_results(con, 2015, model="elo")
    draws = rows[rows["home_score"].eq(rows["away_score"])]
    if not draws.empty:
        assert draws["model_correct"].isna().all()


def test_available_models_lists_what_is_loaded(con):
    models = q.available_models(con)
    assert "elo" in models
    assert all(m in q.PREDICTION_SOURCES for m in models)


# --- scorigami ------------------------------------------------------------


def test_every_scoreline_is_winner_first(con):
    """Winner-loser orientation: nothing sits above the diagonal."""
    grid = q.scorigami(con)
    assert (grid["winner_score"] >= grid["loser_score"]).all()


def test_draws_sit_on_the_diagonal(con):
    grid = q.scorigami(con)
    draws = grid[grid["is_draw"]]
    assert (draws["winner_score"] == draws["loser_score"]).all()
    assert (grid[~grid["is_draw"]]["winner_score"]
            > grid[~grid["is_draw"]]["loser_score"]).all()


def test_the_two_orientations_are_one_scoreline(con):
    """A home-away grid would split 24-12 from 12-24 and halve every count.
    Counting winner-first, the totals have to add back to every match."""
    grid = q.scorigami(con)
    played = con.execute("""
        SELECT count(*) FROM fct_match
        WHERE match_type = 'premiership' AND result_type = 'played'
          AND home_score IS NOT NULL AND away_score IS NOT NULL
    """).fetchone()[0]
    assert int(grid["occurrences"].sum()) == played


def test_first_occurrence_is_chronological(con):
    """match_seq restarts every season, so ordering by it across seasons
    picks whichever match had the lowest number in its own season -- the
    first 3-0 came out as 2009 when it was 1998."""
    grid = q.scorigami(con)
    assert (grid["first_date"].dt.year == grid["first_season"]).all()
    assert (grid["first_date"] <= grid["last_date"]).all()
    assert (grid["first_season"] <= grid["last_season"]).all()


def test_scorigami_can_be_scoped_to_an_era(con):
    modern = q.scorigami(con, from_season=2015)
    assert (modern["first_season"] >= 2015).all()
    assert modern["occurrences"].sum() < q.scorigami(con)["occurrences"].sum()


def test_margin_and_total_are_consistent(con):
    grid = q.scorigami(con)
    assert (grid["total_points"]
            == grid["winner_score"] + grid["loser_score"]).all()
    assert (grid["margin"]
            == grid["winner_score"] - grid["loser_score"]).all()


def test_saturation_only_ever_climbs(con):
    sat = q.scorigami_saturation(con)
    assert sat["unique_total"].is_monotonic_increasing
    assert sat["season"].is_monotonic_increasing


def test_saturation_ends_at_the_distinct_count(con):
    sat = q.scorigami_saturation(con)
    assert int(sat["unique_total"].iloc[-1]) == len(q.scorigami(con))


def test_new_scorelines_sum_to_the_total(con):
    sat = q.scorigami_saturation(con)
    assert int(sat["new_scorelines"].sum()) == len(q.scorigami(con))


def test_parity_shares_are_shares(con):
    parity = q.scorigami_parity(con)
    assert ((parity["even_share"] >= 0) & (parity["even_share"] <= 1)).all()


def test_facts_cover_the_tiles(con):
    facts = q.scorigami_facts(con)
    for key in ("unique_scorelines", "matches", "once_only", "newest",
                "commonest", "biggest", "widest"):
        assert key in facts
    assert facts["once_only"] <= facts["unique_scorelines"]


def test_the_most_played_scoreline_really_is(con):
    facts = q.scorigami_facts(con)
    assert (facts["commonest"]["occurrences"]
            == q.scorigami(con)["occurrences"].max())


def test_gaps_are_scorelines_with_no_match(con):
    grid = q.scorigami(con)
    gaps = q.scorigami_gaps(grid)
    played = {(int(w), int(l)) for w, l
              in zip(grid["winner_score"], grid["loser_score"])}
    assert not {(int(w), int(l)) for w, l
                in zip(gaps["winner_score"], gaps["loser_score"])} & played


def test_gaps_stay_inside_the_triangle(con):
    gaps = q.scorigami_gaps(q.scorigami(con))
    assert (gaps["winner_score"] >= gaps["loser_score"]).all()


def test_gaps_and_played_fill_the_triangle(con):
    """Every cell in the region is either played or a gap, so the two
    counts have to add up to the triangle's area."""
    grid = q.scorigami(con)
    top = int(grid["winner_score"].max())
    inside = grid[(grid["winner_score"] <= top) & (grid["loser_score"] <= top)]
    area = (top + 1) * (top + 2) // 2
    assert len(inside) + len(q.scorigami_gaps(grid)) == area


def test_gaps_can_be_capped(con):
    gaps = q.scorigami_gaps(q.scorigami(con), max_score=40)
    assert (gaps["winner_score"] <= 40).all()


def test_ordinary_gaps_come_first(con):
    """A gap at 88-74 only means not yet; a gap at 15-13 is the
    interesting kind, so the low-scoring ones sort to the top."""
    gaps = q.scorigami_gaps(q.scorigami(con))
    assert gaps["total_points"].is_monotonic_increasing


def test_gaps_of_an_empty_grid_are_empty():
    assert q.scorigami_gaps(pd.DataFrame()).empty


# --- the match predictor --------------------------------------------------


def test_the_predictor_reproduces_the_attack_defence_model(con):
    """The page recomputes each model's formula from stored parameters, so
    the formula has to be the model's own. Run against output the model
    itself produced -- not the hand-built fixture table, which could agree
    with a wrong formula -- it must return what the model stored. If it
    drifts, the page grades a model it cannot reproduce.
    """
    import math

    from nrl.transform import (AttackDefenceConfig, AttackDefenceModel,
                               ClubResolver)

    matches = con.execute("SELECT * FROM fct_match").df()
    resolver = ClubResolver.load(Path("reference"))
    history = AttackDefenceModel(resolver, AttackDefenceConfig()).run(matches)

    home = history[history["is_home"]].set_index("match_id")
    away = history[~history["is_home"]].set_index("match_id")
    checked = 0
    for match_id, h in home.tail(30).iterrows():
        if match_id not in away.index or not h["margin_sd"]:
            continue
        a = away.loc[match_id]
        exp_home = (h["league_mean_points"] + h["attack_before"]
                    - a["defence_before"] + h["home_advantage_points"] / 2)
        exp_away = (h["league_mean_points"] + a["attack_before"]
                    - h["defence_before"] - h["home_advantage_points"] / 2)
        margin = exp_home - exp_away
        p = 0.5 * (1 + math.erf(margin / h["margin_sd"] / math.sqrt(2)))
        # The stored ratings are rounded to 2dp and the stored margin is
        # computed from unrounded ones, so four rounded inputs compound.
        # The tolerance covers that and nothing larger -- a real formula
        # difference would be points, not hundredths.
        assert margin == pytest.approx(h["expected_margin"], abs=0.05)
        assert p == pytest.approx(h["win_probability"], abs=0.005)
        checked += 1
    assert checked >= 5


def test_the_predictor_answers_for_every_loaded_model(con):
    out = q.predict_match(con, "penrith", "melbourne")
    assert set(out["models"]) >= {"elo", "attack_defence"}
    for model in out["models"].values():
        assert 0.0 <= model["p_home"] <= 1.0
        assert model["detail"]


def test_home_advantage_moves_the_prediction(con):
    home = q.predict_match(con, "penrith", "melbourne")
    neutral = q.predict_match(con, "penrith", "melbourne", neutral=True)
    assert (home["models"]["elo"]["p_home"]
            > neutral["models"]["elo"]["p_home"])


def test_a_neutral_fixture_is_symmetric(con):
    """With no home advantage, swapping the sides has to mirror the
    probability -- any asymmetry means a side is being favoured by
    position rather than by rating."""
    a = q.predict_match(con, "penrith", "melbourne", neutral=True)
    b = q.predict_match(con, "melbourne", "penrith", neutral=True)
    for model in ("elo", "attack_defence"):
        assert (a["models"][model]["p_home"]
                == pytest.approx(1 - b["models"][model]["p_home"], abs=1e-6))


def test_an_unknown_club_is_simply_absent(con):
    """Rather than predicted at the league average, which would look like
    a real forecast."""
    out = q.predict_match(con, "penrith", "no-such-club")
    assert out["models"] == {}


def test_the_margin_distribution_is_a_distribution(con):
    out = q.predict_match(con, "penrith", "melbourne")
    if out["margin"] is not None:
        assert out["margin"]["probability"].sum() == pytest.approx(1.0,
                                                                   abs=0.02)
        assert (out["margin"]["probability"] >= 0).all()


# --- scoring the models ---------------------------------------------------


def test_the_scorecard_ranks_by_brier(con):
    card = q.model_scorecard(con, 2000)
    assert not card.empty
    assert card["brier"].is_monotonic_increasing


def test_the_murphy_split_reconstructs_the_brier(con):
    """brier = reliability - resolution + uncertainty, up to the binning."""
    card = q.model_scorecard(con, 2000)
    assert (card["decomposition_error"] < 0.01).all()


def test_every_model_is_scored_on_the_same_matches(con):
    """Joined on match_id, so the comparison is like for like rather than
    three separately scored populations."""
    card = q.model_scorecard(con, 2000)
    assert card["matches"].nunique() == 1


def test_uncertainty_is_shared(con):
    """It is a property of the outcomes, not of any model."""
    card = q.model_scorecard(con, 2000)
    assert card["uncertainty"].nunique() == 1


def test_a_draw_counts_as_half_a_win(con):
    """The tuning runs score draws this way, so the page must too or its
    numbers will not match them."""
    assert q._outcome(pd.Series([5, -5, 0])).tolist() == [1.0, 0.0, 0.5]


def test_calibration_buckets_cover_every_model(con):
    cal = q.model_calibration(con, 2000)
    assert set(cal["model"]) == set(q.MODEL_LABELS.values())
    assert (cal["matches"] > 0).all()


def test_skill_by_season_skips_thin_seasons(con):
    """A twenty-match season gives a skill score that is mostly noise."""
    skill = q.model_skill_by_season(con)
    assert (skill["matches"] >= 20).all()


def test_alignment_drops_matches_a_model_could_not_predict():
    """The score model needs a fitting window, so its earliest predictions
    are missing. Dropping nulls per model grades each on a different
    population, and the one with the shortest history gets the easiest
    subset -- which is exactly backwards."""
    frame = pd.DataFrame({
        "match_id": [1, 2, 3],
        "elo": [0.6, 0.5, 0.7],
        "score_model": [None, 0.55, 0.65],
    })
    aligned = q.align_predictions(frame, ["elo", "score_model"])
    assert len(aligned) == 2
    assert aligned["elo"].notna().all()
    assert aligned["score_model"].notna().all()


def test_alignment_can_be_turned_off():
    frame = pd.DataFrame({"elo": [0.6, 0.5], "score_model": [None, 0.55]})
    assert len(q.align_predictions(frame, ["elo", "score_model"],
                                   common_only=False)) == 2


def test_alignment_of_an_absent_model_is_empty():
    frame = pd.DataFrame({"elo": [0.6]})
    assert q.align_predictions(frame, ["nope"]).empty


def test_accuracy_is_a_proportion_not_a_percentage(con):
    """It is multiplied up for display; storing it already scaled would
    make it the only metric on the scorecard that is not a fraction."""
    card = q.model_scorecard(con, 2000)
    assert ((card["accuracy"] > 0.3) & (card["accuracy"] < 1.0)).all()
