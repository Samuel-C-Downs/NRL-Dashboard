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


def season_results(con: duckdb.DuckDBPyConnection, season: int,
                   season_slug: str | None = None) -> pd.DataFrame:
    """Every match of a season in the order it was played."""
    slug_filter = "AND m.season_slug = ?" if season_slug else ""
    params: list = [season]
    if season_slug:
        params.append(season_slug)

    return con.execute(f"""
        SELECT m.match_id, m.match_date, m.round_label, m.round_number,
               m.round_theme, m.finals_stage, m.is_finals,
               h.short_name AS home, m.home_score,
               a.short_name AS away, m.away_score,
               m.margin, m.is_draw, m.result_type,
               v.venue_name, m.is_neutral_venue,
               m.attendance, m.attendance_shared_by
        FROM fct_match m
        LEFT JOIN dim_club h ON h.club_id = m.home_club_id
        LEFT JOIN dim_club a ON a.club_id = m.away_club_id
        LEFT JOIN dim_venue v USING (venue_id)
        WHERE m.season = ? {slug_filter}
        ORDER BY m.match_seq
    """, params).df()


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
