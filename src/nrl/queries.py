"""The dashboard's data layer: SQL over the silver Parquet files.

Deliberately free of any Streamlit import, so every query here is testable
without a browser and reusable from a notebook or a script. The app wraps
these in caching decorators; it does not contain SQL of its own.

**Why this does not open data/gold/nrl.duckdb.** That file stores each table
as a view over an absolute Parquet path, which is fine on the machine that
built it and broken anywhere else -- a deployed app checks the repo out at a
different path, and every view fails with a missing file. So the connection
here is in-memory, with views registered over paths resolved at call time.
The .duckdb file remains useful for ad-hoc local querying; nothing depends
on it.

Ladders are computed from wins, draws and losses rather than read from a
stored column, because competition points have not always been 2-1-0. The
modern scale is the default and `points_per_win` overrides it, with the
underlying W/D/L and for/against always returned so a reader can judge for
themselves.
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import pandas as pd

from .config import SILVER_DIR

log = logging.getLogger(__name__)

# Views the app expects. Missing ones are skipped rather than fatal, so a
# partially built warehouse still runs -- a page that needs a missing table
# fails on its own rather than taking the whole app down.
VIEWS = (
    "fct_match",
    "fct_match_other",
    "fct_team_match",
    "dim_club",
    "dim_venue",
    "dim_season",
    "dim_premiership",
    "fct_elo",
    "fct_elo_season",
    "dim_home_advantage",
    "fct_attack_defence",
    "fct_attack_defence_season",
    "fct_score_model",
    "dim_score_fit",
    "fct_score_club",
)

MODELS = {
    "elo": ("fct_elo", "rating_after"),
    "attack_defence": ("fct_attack_defence", "rating_after"),
}


def connect(silver_dir: Path | None = None) -> duckdb.DuckDBPyConnection:
    """In-memory connection with a view over each Parquet file present."""
    silver_dir = Path(silver_dir or SILVER_DIR)
    con = duckdb.connect(":memory:")
    found = []
    for name in VIEWS:
        path = silver_dir / f"{name}.parquet"
        if path.exists():
            con.execute(f"CREATE VIEW {name} AS "
                        f"SELECT * FROM read_parquet('{path.as_posix()}')")
            found.append(name)
    if not found:
        raise FileNotFoundError(
            f"no silver tables in {silver_dir} -- run scratch_build.py first")
    log.info("registered %d views from %s", len(found), silver_dir)
    return con


def available_views(con: duckdb.DuckDBPyConnection) -> set[str]:
    rows = con.execute("SELECT table_name FROM information_schema.tables").fetchall()
    return {r[0] for r in rows}


# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------


def seasons(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every season, newest first, with enough to label a picker."""
    return con.execute("""
        SELECT season_slug, year, era, title, matches, clubs, rounds,
               finals_matches, is_split_season, first_date, last_date,
               total_attendance
        FROM dim_season
        ORDER BY year DESC, season_slug
    """).df()


def clubs(con: duckdb.DuckDBPyConnection,
          active_only: bool = False) -> pd.DataFrame:
    """Clubs with their career totals, strongest first."""
    where = "WHERE status = 'active'" if active_only else ""
    return con.execute(f"""
        SELECT club_id, club_name, short_name, status, heritage_club_id,
               slug_count, first_season, last_season, seasons_played,
               matches, wins, draws, losses, lineage_note
        FROM dim_club {where}
        ORDER BY matches DESC, club_name
    """).df()


# ---------------------------------------------------------------------------
# A season
# ---------------------------------------------------------------------------


def ladder(con: duckdb.DuckDBPyConnection, season: int,
           season_slug: str | None = None,
           points_per_win: int = 2, points_per_draw: int = 1,
           up_to_round: int | None = None) -> pd.DataFrame:
    """Regular-season ladder. Finals are excluded -- they decide the
    premiership, not the ladder.

    `up_to_round` reconstructs the ladder as it stood after a given round,
    which is what makes a season explorer worth using.
    """
    slug_filter = "AND t.season_slug = ?" if season_slug else ""
    round_filter = "AND t.round_number <= ?" if up_to_round else ""
    params: list = [season]
    if season_slug:
        params.append(season_slug)
    if up_to_round:
        params.append(up_to_round)

    return con.execute(f"""
        SELECT
            c.club_name,
            c.short_name,
            t.club_id,
            count(*)                                    AS played,
            count(*) FILTER (WHERE t.result = 'W')      AS wins,
            count(*) FILTER (WHERE t.result = 'D')      AS draws,
            count(*) FILTER (WHERE t.result = 'L')      AS losses,
            sum(t.points_for)                           AS points_for,
            sum(t.points_against)                       AS points_against,
            sum(t.points_for) - sum(t.points_against)   AS differential,
            count(*) FILTER (WHERE t.result = 'W') * {points_per_win}
              + count(*) FILTER (WHERE t.result = 'D') * {points_per_draw}
                                                        AS competition_points
        FROM fct_team_match t
        JOIN dim_club c USING (club_id)
        WHERE t.season = ?
          AND t.match_type = 'premiership'
          AND t.result_type = 'played'
          AND NOT t.is_finals
          {slug_filter}
          {round_filter}
        GROUP BY 1, 2, 3
        ORDER BY competition_points DESC, differential DESC, points_for DESC
    """, params).df()


# Where each model's home-side probability lives. The score model is
# already match-oriented; the two rating models carry a row per side, so
# the home one is selected.
PREDICTION_SOURCES = {
    "elo": "SELECT match_id, win_probability FROM fct_elo WHERE is_home",
    "attack_defence": ("SELECT match_id, win_probability "
                       "FROM fct_attack_defence WHERE is_home"),
    "score_model": "SELECT match_id, win_probability FROM fct_score_model",
}


def season_results(con: duckdb.DuckDBPyConnection, season: int,
                   season_slug: str | None = None,
                   model: str | None = None) -> pd.DataFrame:
    """Every match of a season in the order it was played.

    With `model`, each row also carries what that model thought before the
    match: the home side's win probability, which side it favoured, and
    whether it was right. Every model here is strictly backward-looking --
    the rating going into a match never sees that match -- so this is a
    fair record of what was predicted, not a result dressed up as one.

    `model_correct` is NULL for a draw and for a match with no score. A
    draw is scored as half a win when the models are evaluated, so calling
    the prediction right or wrong would contradict the scoring the rest of
    the project uses.
    """
    slug_filter = "AND m.season_slug = ?" if season_slug else ""
    params: list = [season]
    if season_slug:
        params.append(season_slug)

    source = PREDICTION_SOURCES.get(model or "")
    if model and model not in PREDICTION_SOURCES:
        raise ValueError(f"unknown model {model!r}; "
                         f"expected one of {sorted(PREDICTION_SOURCES)}")
    available = source is not None and _source_table(model) in available_views(con)

    prediction_cols = ("""
             , p.win_probability                     AS home_win_probability
             , CASE WHEN p.win_probability IS NULL THEN NULL
                    WHEN p.win_probability >= 0.5 THEN h.short_name
                    ELSE a.short_name END            AS model_favourite
             -- How sure the model was about the side it named, rather than
             -- about the home side. A 34% home win is the model being 66%
             -- sure of the away side, and reading that off the home number
             -- means inverting it in your head on every other row.
             , greatest(p.win_probability,
                        1 - p.win_probability)       AS model_confidence
             , CASE WHEN p.win_probability IS NULL
                      OR m.home_score IS NULL OR m.away_score IS NULL
                      OR m.home_score = m.away_score THEN NULL
                    ELSE (p.win_probability >= 0.5)
                       = (m.home_score > m.away_score)
               END                                   AS model_correct
    """ if available else "")
    prediction_join = (f"LEFT JOIN ({source}) p ON p.match_id = m.match_id"
                       if available else "")

    return con.execute(f"""
        SELECT m.match_id, m.match_date, m.round_label, m.round_number,
               m.round_theme, m.finals_stage, m.is_finals,
               h.short_name AS home, m.home_score,
               a.short_name AS away, m.away_score,
               m.margin, m.is_draw, m.result_type,
               v.venue_name, m.is_neutral_venue,
               m.attendance, m.attendance_shared_by
               {prediction_cols}
        FROM fct_match m
        LEFT JOIN dim_club h ON h.club_id = m.home_club_id
        LEFT JOIN dim_club a ON a.club_id = m.away_club_id
        LEFT JOIN dim_venue v USING (venue_id)
        {prediction_join}
        WHERE m.season = ? {slug_filter}
        ORDER BY m.match_seq
    """, params).df()


def _source_table(model: str | None) -> str:
    return {"elo": "fct_elo", "attack_defence": "fct_attack_defence",
            "score_model": "fct_score_model"}.get(model or "", "")


def available_models(con: duckdb.DuckDBPyConnection) -> list[str]:
    """Which models have ratings loaded, in the order they are offered."""
    views = available_views(con)
    return [m for m in PREDICTION_SOURCES if _source_table(m) in views]


def recent_form(con: duckdb.DuckDBPyConnection, season: int,
                last_n: int = 5) -> pd.DataFrame:
    """Each club's last `last_n` results in a season, most recent first.

    The string reads left to right as oldest to newest, which is how a form
    guide is normally shown.
    """
    return con.execute("""
        WITH ranked AS (
            SELECT t.club_id, t.result, t.match_seq, t.points_for,
                   t.points_against,
                   row_number() OVER (PARTITION BY t.club_id
                                      ORDER BY t.match_seq DESC) AS recency
            FROM fct_team_match t
            WHERE t.season = ?
              AND t.match_type = 'premiership'
              AND t.result_type = 'played'
        )
        SELECT c.club_name, c.short_name, r.club_id,
               string_agg(r.result, '' ORDER BY r.match_seq) AS form,
               count(*) FILTER (WHERE r.result = 'W')        AS recent_wins,
               sum(r.points_for) - sum(r.points_against)     AS recent_diff
        FROM ranked r
        JOIN dim_club c USING (club_id)
        WHERE r.recency <= ?
        GROUP BY 1, 2, 3
        ORDER BY recent_wins DESC, recent_diff DESC
    """, [season, last_n]).df()


# ---------------------------------------------------------------------------
# A club
# ---------------------------------------------------------------------------


def club_seasons(con: duckdb.DuckDBPyConnection, club_id: str,
                 roll_up: bool = False) -> pd.DataFrame:
    """Season-by-season record for one club.

    `roll_up` attributes predecessor clubs' seasons to the modern club, for
    the two lineages where that was the decision -- St George and Illawarra
    into the Dragons. Wests Tigers inherits nothing, so rolling up changes
    nothing there.
    """
    join = ("JOIN dim_club c ON c.heritage_club_id = ?" if roll_up
            else "JOIN dim_club c ON c.club_id = ?")
    return con.execute(f"""
        SELECT t.season,
               any_value(c.club_name)                       AS club_name,
               count(*)                                     AS played,
               count(*) FILTER (WHERE t.result = 'W')        AS wins,
               count(*) FILTER (WHERE t.result = 'D')        AS draws,
               count(*) FILTER (WHERE t.result = 'L')        AS losses,
               round(100.0 * count(*) FILTER (WHERE t.result = 'W')
                     / nullif(count(*) FILTER (WHERE t.result IS NOT NULL), 0),
                     1)                                     AS win_pct,
               sum(t.points_for)                            AS points_for,
               sum(t.points_against)                        AS points_against,
               count(*) FILTER (WHERE t.finals_stage = 'grand_final')
                                                            AS grand_finals,
               sum(t.attendance_share) FILTER (WHERE t.is_home)
                                                            AS home_attendance
        FROM fct_team_match t
        {join} AND c.club_id = t.club_id
        WHERE t.match_type = 'premiership' AND t.result_type = 'played'
        GROUP BY t.season
        ORDER BY t.season
    """, [club_id]).df()


def head_to_head(con: duckdb.DuckDBPyConnection, club_a: str,
                 club_b: str) -> pd.DataFrame:
    """Every meeting between two clubs, newest first."""
    return con.execute("""
        SELECT m.match_id, m.season, m.match_date, m.round_label,
               m.finals_stage,
               h.short_name AS home, m.home_score,
               a.short_name AS away, m.away_score,
               m.margin, m.winner_club_id, m.is_draw,
               v.venue_name, m.is_neutral_venue, m.attendance
        FROM fct_match m
        LEFT JOIN dim_club h ON h.club_id = m.home_club_id
        LEFT JOIN dim_club a ON a.club_id = m.away_club_id
        LEFT JOIN dim_venue v USING (venue_id)
        WHERE m.match_type = 'premiership'
          AND ((m.home_club_id = ? AND m.away_club_id = ?)
            OR (m.home_club_id = ? AND m.away_club_id = ?))
        ORDER BY m.match_date DESC
    """, [club_a, club_b, club_b, club_a]).df()


def head_to_head_summary(con: duckdb.DuckDBPyConnection, club_a: str,
                         club_b: str) -> pd.DataFrame:
    """One row: the overall record between two clubs."""
    return con.execute("""
        SELECT count(*)                                        AS played,
               count(*) FILTER (WHERE winner_club_id = ?)      AS a_wins,
               count(*) FILTER (WHERE winner_club_id = ?)      AS b_wins,
               count(*) FILTER (WHERE is_draw)                 AS draws,
               min(season)                                     AS first_season,
               max(season)                                     AS last_season,
               max(abs(margin))                                AS biggest_margin
        FROM fct_match
        WHERE match_type = 'premiership' AND result_type = 'played'
          AND ((home_club_id = ? AND away_club_id = ?)
            OR (home_club_id = ? AND away_club_id = ?))
    """, [club_a, club_b, club_a, club_b, club_b, club_a]).df()


# ---------------------------------------------------------------------------
# Ratings
# ---------------------------------------------------------------------------


def rating_timeline(con: duckdb.DuckDBPyConnection, club_ids: list[str],
                    model: str = "elo") -> pd.DataFrame:
    """End-of-season rating for each club, for charting over time."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
    table, column = MODELS[model]
    placeholders = ", ".join("?" for _ in club_ids)
    return con.execute(f"""
        WITH last_of_season AS (
            SELECT season, club_id, {column} AS rating,
                   row_number() OVER (PARTITION BY season, club_id
                                      ORDER BY match_seq DESC) AS recency
            FROM {table}
            WHERE club_id IN ({placeholders})
        )
        SELECT l.season, c.club_name, l.club_id, round(l.rating, 1) AS rating
        FROM last_of_season l
        JOIN dim_club c USING (club_id)
        WHERE l.recency = 1
        ORDER BY l.season, c.club_name
    """, club_ids).df()


def peak_ratings(con: duckdb.DuckDBPyConnection, model: str = "elo",
                 top: int = 20) -> pd.DataFrame:
    """The highest rating each club ever reached, and when."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}")
    table, column = MODELS[model]
    return con.execute(f"""
        WITH peaks AS (
            SELECT club_id, season, match_date, {column} AS rating,
                   row_number() OVER (PARTITION BY club_id
                                      ORDER BY {column} DESC) AS rank
            FROM {table}
        )
        SELECT c.club_name, p.season, p.match_date,
               round(p.rating, 1) AS peak_rating
        FROM peaks p JOIN dim_club c USING (club_id)
        WHERE p.rank = 1
        ORDER BY p.rating DESC
        LIMIT {int(top)}
    """).df()


def biggest_upsets(con: duckdb.DuckDBPyConnection, top: int = 20,
                   model: str = "elo") -> pd.DataFrame:
    """Wins by the side the ratings least expected to win."""
    table = MODELS[model][0]
    return con.execute(f"""
        SELECT r.season, r.match_date,
               c.short_name AS winner, o.short_name AS loser,
               r.margin, round(100 * r.win_probability, 1) AS win_pct
        FROM {table} r
        JOIN dim_club c ON c.club_id = r.club_id
        JOIN dim_club o ON o.club_id = r.opponent_club_id
        WHERE r.margin > 0
        ORDER BY r.win_probability
        LIMIT {int(top)}
    """).df()


# ---------------------------------------------------------------------------
# Models and diagnostics
# ---------------------------------------------------------------------------


def model_predictions(con: duckdb.DuckDBPyConnection,
                      from_season: int | None = None) -> pd.DataFrame:
    """All three models' home-side probability for the same matches.

    Joined on match_id, so the comparison is like for like rather than
    three separately scored populations.
    """
    views = available_views(con)
    pieces = []
    if "fct_elo" in views:
        pieces.append(("elo", "SELECT match_id, season, margin, "
                              "win_probability FROM fct_elo WHERE is_home"))
    if "fct_attack_defence" in views:
        pieces.append(("attack_defence",
                       "SELECT match_id, season, margin, win_probability "
                       "FROM fct_attack_defence WHERE is_home"))
    if "fct_score_model" in views:
        pieces.append(("score_model",
                       "SELECT match_id, season, margin, win_probability "
                       "FROM fct_score_model"))
    if not pieces:
        return pd.DataFrame()

    name, sql = pieces[0]
    query = f"SELECT b.match_id, b.season, b.margin, " \
            f"b.win_probability AS {name}"
    joins = ""
    for i, (other, other_sql) in enumerate(pieces[1:], start=1):
        query += f", j{i}.win_probability AS {other}"
        joins += f" LEFT JOIN ({other_sql}) j{i} USING (match_id)"
    query += f" FROM ({sql}) b{joins}"
    if from_season:
        query += f" WHERE b.season >= {int(from_season)}"
    return con.execute(query).df()


def season_predictability(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """How predictable each season was, and how even.

    The pairing is the project's most interesting finding: model skill
    tracks competitive balance at r = 0.87, so a season the model reads
    badly is usually an even one rather than a failure of the model.
    """
    return con.execute("""
        WITH outcomes AS (
            SELECT season,
                   CASE WHEN margin > 0 THEN 1.0
                        WHEN margin = 0 THEN 0.5 ELSE 0.0 END AS actual,
                   win_probability AS predicted
            FROM fct_elo WHERE is_home
        ),
        per_season AS (
            SELECT season, count(*) AS matches,
                   avg(actual) AS home_win_rate,
                   avg((predicted - actual) * (predicted - actual)) AS brier
            FROM outcomes GROUP BY season
        ),
        baseline AS (
            SELECT o.season,
                   avg((p.home_win_rate - o.actual)
                       * (p.home_win_rate - o.actual)) AS base_brier
            FROM outcomes o JOIN per_season p USING (season)
            GROUP BY o.season
        )
        SELECT p.season, p.matches,
               round(p.home_win_rate, 3)  AS home_win_rate,
               round(p.brier, 4)          AS brier,
               round(b.base_brier, 4)     AS baseline,
               round(1 - p.brier / nullif(b.base_brier, 0), 4) AS skill
        FROM per_season p JOIN baseline b USING (season)
        ORDER BY p.season
    """).df()


def home_advantage_history(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Home advantage per season.

    Two different numbers, and conflating them was a real bug: `implied` is
    what that season's own matches suggest, `used` is what the model applied
    and comes from the ten seasons BEFORE it.
    """
    return con.execute("""
        SELECT season, matches,
               home_win_rate,
               home_advantage_implied AS implied,
               home_advantage         AS used,
               is_derived
        FROM dim_home_advantage
        ORDER BY season
    """).df()


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def records(con: duckdb.DuckDBPyConnection, top: int = 10) -> dict[str, pd.DataFrame]:
    """A handful of all-time lists, keyed by a readable title."""
    out = {}

    out["Biggest winning margins"] = con.execute(f"""
        SELECT m.season, m.match_date, h.short_name AS home, m.home_score,
               a.short_name AS away, m.away_score, abs(m.margin) AS margin
        FROM fct_match m
        JOIN dim_club h ON h.club_id = m.home_club_id
        JOIN dim_club a ON a.club_id = m.away_club_id
        WHERE m.result_type = 'played' AND m.match_type = 'premiership'
        ORDER BY abs(m.margin) DESC LIMIT {int(top)}
    """).df()

    out["Highest scoring matches"] = con.execute(f"""
        SELECT m.season, m.match_date, h.short_name AS home, m.home_score,
               a.short_name AS away, m.away_score,
               m.home_score + m.away_score AS total
        FROM fct_match m
        JOIN dim_club h ON h.club_id = m.home_club_id
        JOIN dim_club a ON a.club_id = m.away_club_id
        WHERE m.result_type = 'played' AND m.match_type = 'premiership'
        ORDER BY total DESC LIMIT {int(top)}
    """).df()

    out["Biggest crowds"] = con.execute(f"""
        SELECT m.season, m.round_label, h.short_name AS home,
               a.short_name AS away, m.attendance,
               m.attendance_shared_by AS shared_by, v.venue_name
        FROM fct_match m
        JOIN dim_club h ON h.club_id = m.home_club_id
        JOIN dim_club a ON a.club_id = m.away_club_id
        LEFT JOIN dim_venue v USING (venue_id)
        WHERE m.attendance IS NOT NULL
        ORDER BY m.attendance DESC, m.match_id LIMIT {int(top)}
    """).df()

    out["Most grand finals won"] = con.execute(f"""
        SELECT c.club_name,
               count(*) FILTER (WHERE m.winner_club_id = c.club_id) AS won,
               count(*) AS appearances
        FROM fct_match m
        JOIN dim_club c ON c.club_id IN (m.home_club_id, m.away_club_id)
        WHERE m.finals_stage = 'grand_final'
        GROUP BY 1 ORDER BY won DESC, appearances DESC LIMIT {int(top)}
    """).df()

    out["Most used venues"] = con.execute(f"""
        SELECT venue_name, matches, first_year, last_year, mean_attendance
        FROM dim_venue ORDER BY matches DESC LIMIT {int(top)}
    """).df()

    return out


# ---------------------------------------------------------------------------
# The honour roll
# ---------------------------------------------------------------------------


def premierships(con, season: int | None = None) -> pd.DataFrame:
    """One row per season: who held the premiership, who topped the ladder.

    `premier_club_id` is the title actually held and `derived_premier_club_id`
    is who won the deciding match -- they differ wherever a title was
    stripped, which is why both are carried through to the dashboard rather
    than resolved here.
    """
    where = "WHERE p.season = ?" if season is not None else ""
    params = [season] if season is not None else []
    return con.execute(f"""
        SELECT p.season,
               p.season_slug,
               p.era,
               p.premier_club_id,
               pc.club_name       AS premier_club_name,
               pc.short_name      AS premier_short_name,
               p.derived_premier_club_id,
               dc.club_name       AS derived_premier_club_name,
               p.minor_premier_club_id,
               mc.club_name       AS minor_premier_club_name,
               mc.short_name      AS minor_premier_short_name,
               p.premier_was_minor_premier,
               p.decided_by,
               p.decider_match_id,
               p.status,
               p.confidence,
               p.finalists,
               p.finalist_count,
               p.note
        FROM dim_premiership p
        LEFT JOIN dim_club pc ON pc.club_id = p.premier_club_id
        LEFT JOIN dim_club dc ON dc.club_id = p.derived_premier_club_id
        LEFT JOIN dim_club mc ON mc.club_id = p.minor_premier_club_id
        {where}
        ORDER BY p.season
    """, params).df()


def honour_roll(con, roll_up: bool = False) -> pd.DataFrame:
    """Titles per club, held and on-field, most decorated first.

    `roll_up` counts a predecessor's titles against the club that inherits
    its history, which is the right total for "how many have the Dragons
    won" and the wrong one for "how many have St George won". Both are
    offered because the dashboard asks both.
    """
    key = "c.heritage_club_id" if roll_up else "c.club_id"
    return con.execute(f"""
        WITH held AS (
            SELECT {key} AS club_id, p.season
            FROM dim_premiership p JOIN dim_club c
                 ON c.club_id = p.premier_club_id
        ), on_field AS (
            SELECT {key} AS club_id, p.season
            FROM dim_premiership p JOIN dim_club c
                 ON c.club_id = p.derived_premier_club_id
        ), minor AS (
            SELECT {key} AS club_id, p.season
            FROM dim_premiership p JOIN dim_club c
                 ON c.club_id = p.minor_premier_club_id
        ), ids AS (
            SELECT club_id FROM held
            UNION SELECT club_id FROM on_field
            UNION SELECT club_id FROM minor
        )
        SELECT i.club_id,
               c.club_name,
               c.short_name,
               c.status,
               count(DISTINCT h.season)                    AS premierships,
               count(DISTINCT o.season)                    AS grand_finals_won,
               count(DISTINCT m.season)                    AS minor_premierships,
               -- Won on the field and not held. Non-zero only where a title
               -- was stripped, so it is the column that keeps Melbourne's
               -- two grand finals from reading as two premierships.
               greatest(count(DISTINCT o.season)
                        - count(DISTINCT h.season), 0)     AS titles_stripped,
               min(h.season)                               AS first_title,
               max(h.season)                               AS last_title,
               string_agg(DISTINCT h.season::VARCHAR, ', '
                          ORDER BY h.season::VARCHAR)      AS title_seasons
        FROM ids i
        JOIN dim_club c ON c.club_id = i.club_id
        LEFT JOIN held     h ON h.club_id = i.club_id
        LEFT JOIN on_field o ON o.club_id = i.club_id
        LEFT JOIN minor    m ON m.club_id = i.club_id
        GROUP BY 1, 2, 3, 4
        ORDER BY premierships DESC, grand_finals_won DESC, c.club_name
    """).df()


def season_honours(con, season: int) -> dict:
    """The markers one season's ladder needs: premier, minor premier,
    finalists. Returned as plain values because the caller is decorating a
    table rather than joining a frame."""
    rows = premierships(con, season)
    if rows.empty:
        return {"premier": None, "minor_premier": None, "finalists": set(),
                "status": None, "note": "", "derived_premier": None}
    row = rows.iloc[0]
    finalists = [f for f in str(row["finalists"] or "").split("|") if f]
    return {
        "premier": row["premier_club_id"] if pd.notna(row["premier_club_id"]) else None,
        "derived_premier": (row["derived_premier_club_id"]
                            if pd.notna(row["derived_premier_club_id"]) else None),
        "minor_premier": (row["minor_premier_club_id"]
                          if pd.notna(row["minor_premier_club_id"]) else None),
        "finalists": set(finalists),
        "status": row["status"],
        "note": row["note"] or "",
    }


# ---------------------------------------------------------------------------
# Season progression and highlights
# ---------------------------------------------------------------------------

PROGRESSION_METRICS = {
    "competition_points": "Competition points",
    "differential": "Point differential",
    "points_for": "Points for",
    "points_against": "Points against",
    "ladder_position": "Ladder position",
}


def ladder_progression(con: duckdb.DuckDBPyConnection, season: int,
                       season_slug: str | None = None,
                       points_per_win: int = 2,
                       points_per_draw: int = 1) -> pd.DataFrame:
    """Every club's cumulative season, round by round.

    Built on a club x round grid rather than on the matches alone, so a club
    with a bye carries its total forward instead of leaving a gap the line
    chart would interpolate across. Ladder position is computed per round on
    the modern tiebreak (points, then differential, then points scored),
    which is a simplification for the early decades -- it is a visual
    ordering, not a claim about how a 1920s ladder was separated.

    Finals are excluded: they decide the premiership, not the ladder.
    """
    slug_filter = "AND t.season_slug = ?" if season_slug else ""
    params: list = [season]
    if season_slug:
        params.append(season_slug)
    params += [points_per_win, points_per_draw]

    return con.execute(f"""
        WITH played AS (
            SELECT t.club_id, t.round_number, t.result,
                   t.points_for, t.points_against
            FROM fct_team_match t
            WHERE t.season = ?
              {slug_filter}
              AND t.match_type = 'premiership'
              AND t.result_type = 'played'
              AND NOT coalesce(t.is_finals, FALSE)
              AND t.round_number IS NOT NULL
        ), per_round AS (
            SELECT club_id, round_number,
                   sum(CASE result WHEN 'W' THEN ?
                                   WHEN 'D' THEN ? ELSE 0 END) AS pts,
                   sum(points_for)     AS pf,
                   sum(points_against) AS pa,
                   count(*)            AS matches
            FROM played GROUP BY 1, 2
        ), grid AS (
            -- Clubs crossed with rounds, so a bye is a carried total and
            -- not a hole in the line.
            SELECT c.club_id, r.round_number
            FROM (SELECT DISTINCT club_id FROM played) c
            CROSS JOIN (SELECT DISTINCT round_number FROM played) r
        ), running AS (
            SELECT g.club_id, g.round_number,
                   sum(coalesce(p.pts, 0)) OVER w     AS competition_points,
                   sum(coalesce(p.pf, 0)) OVER w      AS points_for,
                   sum(coalesce(p.pa, 0)) OVER w      AS points_against,
                   sum(coalesce(p.matches, 0)) OVER w AS played
            FROM grid g
            LEFT JOIN per_round p
                   ON p.club_id = g.club_id
                  AND p.round_number = g.round_number
            WINDOW w AS (PARTITION BY g.club_id ORDER BY g.round_number)
        )
        SELECT r.club_id, c.club_name, c.short_name,
               r.round_number, r.played,
               r.competition_points,
               r.points_for, r.points_against,
               r.points_for - r.points_against AS differential,
               rank() OVER (PARTITION BY r.round_number
                            ORDER BY r.competition_points DESC,
                                     r.points_for - r.points_against DESC,
                                     r.points_for DESC) AS ladder_position
        FROM running r
        JOIN dim_club c ON c.club_id = r.club_id
        ORDER BY r.club_id, r.round_number
    """, params).df()


def season_highlights(con: duckdb.DuckDBPyConnection, season: int,
                      season_slug: str | None = None,
                      round_number: int | None = None) -> pd.DataFrame:
    """The matches worth pointing at: closest, biggest, loudest, least
    expected.

    One row per highlight so the page can lay them out as tiles without
    knowing which ones exist. The upset needs a model and is omitted when
    no ratings are loaded, rather than failing the whole panel.
    """
    filters = ["m.season = ?", "m.result_type = 'played'",
               "m.match_type = 'premiership'"]
    params: list = [season]
    if season_slug:
        filters.append("m.season_slug = ?")
        params.append(season_slug)
    if round_number is not None:
        filters.append("m.round_number = ?")
        params.append(round_number)
    where = " AND ".join(filters)

    base = f"""
        SELECT m.match_id, m.match_date, m.round_label,
               h.short_name AS home, m.home_score,
               a.short_name AS away, m.away_score,
               abs(m.margin) AS abs_margin,
               m.home_score + m.away_score AS total_points,
               m.attendance, m.attendance_share,
               v.venue_name
        FROM fct_match m
        JOIN dim_club h ON h.club_id = m.home_club_id
        JOIN dim_club a ON a.club_id = m.away_club_id
        LEFT JOIN dim_venue v ON v.venue_id = m.venue_id
        WHERE {where}
    """

    parts = [
        ("Biggest blowout", "abs_margin DESC", "abs_margin", " pt margin"),
        ("Highest scoring", "total_points DESC", "total_points", " points"),
        ("Closest finish", "abs_margin ASC, total_points DESC",
         "abs_margin", " pt margin"),
        ("Biggest crowd", "attendance DESC NULLS LAST", "attendance",
         " at the ground"),
    ]
    frames = []
    for title, order, value_col, unit in parts:
        row = con.execute(f"""
            SELECT '{title}' AS metric, {value_col} AS value,
                   '{unit}' AS unit, *
            FROM ({base}) t ORDER BY {order} LIMIT 1
        """, params).df()
        frames.append(row)

    # The upset is model-derived, so it is optional in a way the rest are not.
    if "fct_elo" in available_views(con):
        upset_filters = ["r.season = ?", "r.margin > 0"]
        upset_params: list = [season]
        if season_slug:
            # fct_elo carries no season_slug; 1997's two premierships are
            # separated through the match it joins to.
            upset_filters.append("m.season_slug = ?")
            upset_params.append(season_slug)
        if round_number is not None:
            upset_filters.append("m.round_number = ?")
            upset_params.append(round_number)
        frames.append(con.execute(f"""
            SELECT 'Biggest upset' AS metric,
                   round(100 * r.win_probability, 1) AS value,
                   '% chance, and won' AS unit,
                   m.match_id, m.match_date, m.round_label,
                   w.short_name AS home, greatest(m.home_score, m.away_score)
                                         AS home_score,
                   l.short_name AS away, least(m.home_score, m.away_score)
                                         AS away_score,
                   abs(m.margin) AS abs_margin,
                   m.home_score + m.away_score AS total_points,
                   m.attendance, m.attendance_share, v.venue_name
            FROM fct_elo r
            JOIN fct_match m ON m.match_id = r.match_id
            JOIN dim_club w ON w.club_id = r.club_id
            JOIN dim_club l ON l.club_id = r.opponent_club_id
            LEFT JOIN dim_venue v ON v.venue_id = m.venue_id
            WHERE {" AND ".join(upset_filters)}
            ORDER BY r.win_probability
            LIMIT 1
        """, upset_params).df())

    out = pd.concat(frames, ignore_index=True)
    return out[out["match_id"].notna()].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Scorigami
# ---------------------------------------------------------------------------
#
# A scorigami is a scoreline that has never happened before. Orientation is
# winner-loser rather than home-away, which was a deliberate choice: 24-12
# and 12-24 are the same scoreline and splitting them across a symmetric
# grid halves every count and doubles the apparent number of unique scores.
# Draws fall on the diagonal, where winner and loser scores are equal.

# NOTE: match_seq restarts at 1 every season, so it orders matches WITHIN a
# season and not across them. Every "first ever" here is therefore ordered
# by date, with match_seq only breaking ties on the same day. Using
# match_seq alone dated the first 3-0 to 2009 when it was 1998 -- it simply
# picked whichever match had the lowest number in its own season.
_SCORIGAMI_BASE = """
    SELECT m.match_id, m.match_date, m.season, m.season_slug,
           row_number() OVER (ORDER BY m.match_date, m.season, m.match_seq)
               AS chrono,
           greatest(m.home_score, m.away_score) AS winner_score,
           least(m.home_score, m.away_score)    AS loser_score,
           m.home_score = m.away_score          AS is_draw,
           CASE WHEN m.home_score >= m.away_score
                THEN h.short_name ELSE a.short_name END AS winner,
           CASE WHEN m.home_score >= m.away_score
                THEN a.short_name ELSE h.short_name END AS loser
    FROM fct_match m
    JOIN dim_club h ON h.club_id = m.home_club_id
    JOIN dim_club a ON a.club_id = m.away_club_id
    WHERE m.match_type = 'premiership'
      AND m.result_type = 'played'
      AND m.home_score IS NOT NULL
      AND m.away_score IS NOT NULL
"""


def scorigami(con: duckdb.DuckDBPyConnection,
              from_season: int | None = None,
              to_season: int | None = None) -> pd.DataFrame:
    """Every scoreline ever recorded, with its count and first occurrence.

    The season filter narrows which matches are counted, so filtering to
    1983+ answers "which scorelines has the four-point-try era produced",
    not "which of today's scorelines first appeared after 1983". The first
    occurrence shown is therefore the first within the window.
    """
    filters, params = [], []
    if from_season is not None:
        filters.append("m.season >= ?")
        params.append(from_season)
    if to_season is not None:
        filters.append("m.season <= ?")
        params.append(to_season)
    extra = (" AND " + " AND ".join(filters)) if filters else ""

    return con.execute(f"""
        WITH scored AS ({_SCORIGAMI_BASE} {extra})
        SELECT winner_score, loser_score,
               any_value(is_draw)                   AS is_draw,
               count(*)                             AS occurrences,
               min(match_date)                      AS first_date,
               max(match_date)                      AS last_date,
               arg_min(winner, chrono)              AS first_winner,
               arg_min(loser, chrono)               AS first_loser,
               arg_min(season, chrono)              AS first_season,
               arg_max(season, chrono)              AS last_season,
               winner_score + loser_score           AS total_points,
               winner_score - loser_score           AS margin
        FROM scored
        GROUP BY winner_score, loser_score
        ORDER BY winner_score, loser_score
    """, params).df()


def scorigami_saturation(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """How the stock of unique scorelines filled up, season by season.

    `new_scorelines` counts first occurrences in that season and `unique
    _total` is the running stock. The curve flattens as the plausible
    scorelines get used up, which is why a new one is now rare.
    """
    return con.execute(f"""
        WITH scored AS ({_SCORIGAMI_BASE}),
        firsts AS (
            SELECT winner_score, loser_score,
                   arg_min(season, chrono) AS first_season
            FROM scored GROUP BY 1, 2
        ), per_season AS (
            SELECT first_season AS season, count(*) AS new_scorelines
            FROM firsts GROUP BY 1
        ), matches AS (
            SELECT season, count(*) AS matches FROM scored GROUP BY 1
        )
        SELECT m.season,
               m.matches,
               coalesce(p.new_scorelines, 0) AS new_scorelines,
               sum(coalesce(p.new_scorelines, 0))
                   OVER (ORDER BY m.season)  AS unique_total,
               coalesce(p.new_scorelines, 0) / m.matches AS new_per_match
        FROM matches m
        LEFT JOIN per_season p ON p.season = m.season
        ORDER BY m.season
    """).df()


def scorigami_parity(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The share of scores that were even, by era.

    The reason the grid is striped. A try went from 3 points to 4 in 1983,
    and a field goal from 2 to 1 in 1971, so after 1983 almost every score
    is built from fours and twos and lands even -- an odd score needs a
    field goal. Before 1983 three-point tries made odd scores ordinary.
    """
    return con.execute(f"""
        WITH scored AS ({_SCORIGAMI_BASE}),
        sides AS (
            SELECT season, winner_score AS score FROM scored
            UNION ALL
            SELECT season, loser_score FROM scored
        )
        SELECT CASE WHEN season < 1971 THEN 'Before 1971'
                    WHEN season < 1983 THEN '1971-1982'
                    ELSE '1983 onwards' END          AS era,
               min(season) AS first_season,
               max(season) AS last_season,
               count(*)                              AS scores,
               avg(CASE WHEN score % 2 = 0 THEN 1.0 ELSE 0 END) AS even_share
        FROM sides
        GROUP BY era
        ORDER BY first_season
    """).df()


def scorigami_facts(con: duckdb.DuckDBPyConnection) -> dict:
    """The handful of numbers the page puts in tiles."""
    grid = scorigami(con)
    if grid.empty:
        return {}
    newest = grid.sort_values("first_date").iloc[-1]
    commonest = grid.sort_values("occurrences").iloc[-1]
    biggest = grid.sort_values("total_points").iloc[-1]
    widest = grid.sort_values("margin").iloc[-1]
    return {
        "unique_scorelines": int(len(grid)),
        "matches": int(grid["occurrences"].sum()),
        "once_only": int((grid["occurrences"] == 1).sum()),
        "newest": newest,
        "commonest": commonest,
        "biggest": biggest,
        "widest": widest,
    }


def scorigami_gaps(grid: pd.DataFrame,
                   max_score: int | None = None) -> pd.DataFrame:
    """Scorelines that could have happened and never have.

    Derived from the grid rather than queried, because "never" is defined
    by absence and there is no row to select. The region is every
    winner-loser pair up to `max_score` with the loser's score no higher
    than the winner's -- the same triangle the grid draws.

    A gap at 88-74 means "not yet"; a gap at 15-13 means something closer
    to "somehow not". Sorted by total points so the ordinary ones come
    first, because those are the interesting ones.
    """
    if grid.empty:
        return pd.DataFrame(columns=["winner_score", "loser_score",
                                     "total_points", "margin"])

    top = int(max_score if max_score is not None
              else grid["winner_score"].max())
    played = {(int(w), int(l)) for w, l
              in zip(grid["winner_score"], grid["loser_score"])}
    missing = [(w, l)
               for w in range(top + 1)
               for l in range(w + 1)
               if (w, l) not in played]
    out = pd.DataFrame(missing, columns=["winner_score", "loser_score"])
    if out.empty:
        return out.assign(total_points=[], margin=[])
    out["total_points"] = out["winner_score"] + out["loser_score"]
    out["margin"] = out["winner_score"] - out["loser_score"]
    return out.sort_values(["total_points", "margin"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Scoring the models
# ---------------------------------------------------------------------------
#
# Every number here is computed from the stored predictions, which were made
# strictly before the match they describe. Each model's rating going into a
# match never sees that match, so a scorecard over any window is an honest
# out-of-sample record rather than a fit statistic.

MODEL_LABELS = {"elo": "Elo", "attack_defence": "Attack / defence",
                "score_model": "Score model"}


def _outcome(margin: pd.Series) -> pd.Series:
    """A draw is half a win. The models are all scored this way, so the
    page must be too or the numbers here will not match the tuning runs."""
    import numpy as np
    return pd.Series(np.where(margin > 0, 1.0,
                              np.where(margin < 0, 0.0, 0.5)),
                     index=margin.index)


def align_predictions(frame: pd.DataFrame, models: list[str],
                      common_only: bool = True) -> pd.DataFrame:
    """Restrict the frame to matches every model predicted.

    The score model needs a fitting window before it can say anything, so
    its earliest predictions are missing. Dropping nulls per model instead
    of across them grades each model on a different population -- and the
    one with the shortest history gets the easiest subset, which is
    exactly backwards. With `common_only` every model is scored on the
    same matches or the comparison is not a comparison.
    """
    present = [m for m in models if m in frame.columns]
    if not present:
        return frame.iloc[0:0]
    if common_only:
        return frame.dropna(subset=present)
    return frame


def model_scorecard(con: duckdb.DuckDBPyConnection,
                    from_season: int | None = None,
                    to_season: int | None = None,
                    common_only: bool = True) -> pd.DataFrame:
    """Brier, skill and the Murphy split, one row per model.

        brier = reliability - resolution + uncertainty

    `reliability` is calibration error, lower better. `resolution` is how
    far predictions move away from the base rate, higher better. These are
    worth more than accuracy: a model can call more winners and still be
    worse, because accuracy ignores how confident it was.
    """
    from .transform import brier_skill_score, murphy_decomposition

    frame = model_predictions(con, from_season)
    if frame.empty:
        return pd.DataFrame()
    if to_season is not None:
        frame = frame[frame["season"] <= to_season]
    frame = frame[frame["margin"].notna()]
    frame = align_predictions(frame, list(MODEL_LABELS), common_only)
    if frame.empty:
        return pd.DataFrame()

    actual = _outcome(frame["margin"]).to_numpy()
    rows = []
    for model in MODEL_LABELS:
        if model not in frame.columns:
            continue
        block = frame[[model]].join(pd.Series(actual, index=frame.index,
                                              name="actual"))
        block = block.dropna()
        if block.empty:
            continue
        predicted = block[model].to_numpy()
        truth = block["actual"].to_numpy()
        split = murphy_decomposition(predicted, truth)
        # murphy_decomposition returns the three components, not the Brier
        # itself; recomputing it directly also checks the identity holds.
        brier = float(((predicted - truth) ** 2).mean())
        rows.append({
            "model": model,
            "label": MODEL_LABELS[model],
            "matches": len(block),
            "brier": brier,
            "decomposition_error": abs(
                brier - (split["reliability"] - split["resolution"]
                         + split["uncertainty"])),
            "skill": brier_skill_score(predicted, truth),
            # The favourite won. A draw counts as neither, the same way it
            # does in the results table.
            "accuracy": float(((predicted >= 0.5) == (truth == 1.0))[
                truth != 0.5].mean()),
            "reliability": split["reliability"],
            "resolution": split["resolution"],
            "uncertainty": split["uncertainty"],
        })
    out = pd.DataFrame(rows)
    return out.sort_values("brier").reset_index(drop=True)


def model_calibration(con: duckdb.DuckDBPyConnection,
                      from_season: int | None = None,
                      to_season: int | None = None,
                      bins: int = 10) -> pd.DataFrame:
    """Predicted probability against what happened, per model.

    The diagonal is an honest model. Above it the outcome happened more
    often than predicted, below it less.
    """
    import numpy as np

    frame = model_predictions(con, from_season)
    if frame.empty:
        return pd.DataFrame()
    if to_season is not None:
        frame = frame[frame["season"] <= to_season]
    frame = frame[frame["margin"].notna()]
    frame = align_predictions(frame, list(MODEL_LABELS))

    actual = _outcome(frame["margin"])
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for model in MODEL_LABELS:
        if model not in frame.columns:
            continue
        block = pd.DataFrame({"p": frame[model], "y": actual}).dropna()
        if block.empty:
            continue
        bucket = np.clip(np.digitize(block["p"], edges) - 1, 0, bins - 1)
        for b, part in block.groupby(bucket):
            rows.append({
                "model": MODEL_LABELS[model],
                "bucket": f"{edges[b]:.0%}-{edges[b + 1]:.0%}",
                "predicted": float(part["p"].mean()),
                "actual": float(part["y"].mean()),
                "matches": int(len(part)),
            })
    return pd.DataFrame(rows)


def model_skill_by_season(con: duckdb.DuckDBPyConnection,
                          from_season: int | None = None) -> pd.DataFrame:
    """Each model's skill score season by season.

    Skill is measured against a base rate recomputed for that season, so a
    season where every match was a coin toss does not read as a failure of
    the model -- which is the point the balance chart then makes directly.
    """
    from .transform import brier_skill_score

    frame = model_predictions(con, from_season)
    if frame.empty:
        return pd.DataFrame()
    frame = frame[frame["margin"].notna()]
    actual = _outcome(frame["margin"])

    rows = []
    for model in MODEL_LABELS:
        if model not in frame.columns:
            continue
        block = pd.DataFrame({"season": frame["season"], "p": frame[model],
                              "y": actual}).dropna()
        for season, part in block.groupby("season"):
            if len(part) < 20:
                continue
            rows.append({
                "season": int(season),
                "model": MODEL_LABELS[model],
                "skill": brier_skill_score(part["p"].to_numpy(),
                                           part["y"].to_numpy()),
                "matches": int(len(part)),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Predicting a fixture
# ---------------------------------------------------------------------------


def _latest(con: duckdb.DuckDBPyConnection, table: str,
            columns: str) -> pd.DataFrame:
    """Each club's most recent row from a ratings table."""
    return con.execute(f"""
        SELECT club_id, {columns} FROM (
            SELECT *, row_number() OVER (PARTITION BY club_id
                                         ORDER BY match_date DESC,
                                                  season DESC,
                                                  match_seq DESC) AS recency
            FROM {table}
        ) WHERE recency = 1
    """).df().set_index("club_id")


def predict_match(con: duckdb.DuckDBPyConnection, home_club_id: str,
                  away_club_id: str, neutral: bool = False) -> dict:
    """What each model would say about a fixture, from its stored state.

    Every formula here is the one the model itself used when it generated
    the predictions the scorecard grades, with the same parameters read
    back from the warehouse -- not a simplified restatement. If a model's
    numbers here disagreed with its stored predictions, the scorecard
    would be grading something the page cannot reproduce.

    Ratings are as at each club's most recent match, so this answers "on
    current form" and not "as at some particular date".
    """
    import math

    views = available_views(con)
    out: dict = {"models": {}, "margin": None, "home": home_club_id,
                 "away": away_club_id, "neutral": neutral}

    # -- Elo: a logistic on the rating difference ---------------------------
    if "fct_elo" in views:
        ratings = _latest(con, "fct_elo", "rating_after, season")
        if home_club_id in ratings.index and away_club_id in ratings.index:
            bonus = 0.0
            if not neutral and "dim_home_advantage" in views:
                table = con.execute(
                    "SELECT home_advantage FROM dim_home_advantage "
                    "ORDER BY season DESC LIMIT 1").fetchone()
                bonus = float(table[0]) if table else 0.0
            diff = (float(ratings.loc[home_club_id, "rating_after"])
                    - float(ratings.loc[away_club_id, "rating_after"]) + bonus)
            out["models"]["elo"] = {
                "label": MODEL_LABELS["elo"],
                "p_home": 1.0 / (1.0 + 10 ** (-diff / 400.0)),
                "detail": f"rating gap {diff:+.0f} including "
                          f"{bonus:.0f} for home advantage",
            }

    # -- Attack/defence: a normal around the expected margin ----------------
    if "fct_attack_defence" in views:
        ad = _latest(con, "fct_attack_defence",
                     "attack_after, defence_after, league_mean_points, "
                     "home_advantage_points, margin_sd")
        if home_club_id in ad.index and away_club_id in ad.index:
            h, a = ad.loc[home_club_id], ad.loc[away_club_id]
            mean_points = float(h["league_mean_points"])
            bonus = 0.0 if neutral else float(h["home_advantage_points"])
            sd = float(h["margin_sd"]) or 1.0
            exp_home = (mean_points + float(h["attack_after"])
                        - float(a["defence_after"]) + bonus / 2.0)
            exp_away = (mean_points + float(a["attack_after"])
                        - float(h["defence_after"]) - bonus / 2.0)
            margin = exp_home - exp_away
            out["models"]["attack_defence"] = {
                "label": MODEL_LABELS["attack_defence"],
                "p_home": 0.5 * (1.0 + math.erf(margin / sd
                                                / math.sqrt(2.0))),
                "detail": f"expected {exp_home:.0f}–{exp_away:.0f}, "
                          f"margin {margin:+.1f} against a spread of {sd:.0f}",
            }

    # -- Score model: two negative binomials -------------------------------
    if {"dim_score_fit", "fct_score_club"} <= views:
        fit_row = con.execute(
            "SELECT * FROM dim_score_fit ORDER BY season DESC LIMIT 1").df()
        if not fit_row.empty:
            fit_row = fit_row.iloc[0]
            season = int(fit_row["season"])
            clubs = con.execute(
                "SELECT club_id, attack_log, defence_log FROM fct_score_club "
                "WHERE season = ?", [season]).df().set_index("club_id")
            if home_club_id in clubs.index and away_club_id in clubs.index:
                from .transform.score_model import (ScoreFit,
                                                    margin_distribution,
                                                    outcome_probabilities)
                fit = ScoreFit(
                    season=season,
                    # fit_table stores exp(baseline) as a readable points
                    # figure, so it has to be logged back.
                    baseline=math.log(float(fit_row["baseline_points"])),
                    home_advantage=float(fit_row["home_advantage_log"]),
                    attack=clubs["attack_log"].to_dict(),
                    defence=clubs["defence_log"].to_dict(),
                    alpha=float(fit_row["alpha"]),
                    matches=int(fit_row["window_matches"]),
                    converged=bool(fit_row["converged"]),
                    shrinkage=float(fit_row["shrinkage"]),
                )
                home_mean, away_mean = fit.means(home_club_id, away_club_id,
                                                 neutral=neutral)
                probs = outcome_probabilities(home_mean, away_mean, fit.alpha)
                out["models"]["score_model"] = {
                    "label": MODEL_LABELS["score_model"],
                    "p_home": probs["p_home_win_or_half_draw"],
                    "p_draw": probs["p_draw"],
                    "detail": f"expected {home_mean:.1f}–{away_mean:.1f}",
                }
                out["margin"] = margin_distribution(home_mean, away_mean,
                                                    fit.alpha)
                out["expected_score"] = (home_mean, away_mean)
    return out
