"""Streamlit's view of the data layer: caching, and nothing else.

Every query lives in `nrl.queries`, which has no Streamlit import and is
covered by tests. This module adds the two caches Streamlit needs and gets
out of the way:

* `@st.cache_resource` for the DuckDB connection -- one per process, not one
  per rerun. A connection is not serialisable, which is what distinguishes
  cache_resource from cache_data.
* `@st.cache_data` for query results, which are DataFrames and are.

Streamlit re-executes the whole script on every interaction, so an uncached
query runs again on every click. The combination that matters is this cache
plus pushing filters into SQL: DuckDB reads only the columns and row groups
a query touches, so a single season's ladder reads a sliver of the file
rather than a century of matches.

The connection deliberately does NOT open data/gold/nrl.duckdb. That file
stores each table as a view over an absolute path, which works on the
machine that built it and fails anywhere else -- including a deployed app,
where the repo is checked out somewhere different.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

import bootstrap  # noqa: F401  -- must precede any nrl import
from nrl import queries as q
from nrl.config import SILVER_DIR


@st.cache_resource(show_spinner=False)
def connection() -> duckdb.DuckDBPyConnection:
    return q.connect(SILVER_DIR)


def warehouse_ready() -> tuple[bool, str]:
    """Whether there is anything to show, and what to say if not."""
    if not Path(SILVER_DIR).exists():
        return False, (
            f"No data yet. `{SILVER_DIR}` does not exist -- run "
            f"`python scratch_build.py` to build the tables, then "
            f"`python scratch_elo.py` and the other model scripts."
        )
    try:
        connection()
    except FileNotFoundError as exc:
        return False, str(exc)
    return True, ""


def dark_mode() -> bool:
    """Whether Streamlit is running its dark theme.

    The charts carry their own palette rather than inheriting Streamlit's,
    so they need to be told which surface they are drawn on -- the dark
    steps are a selected set for the dark background, not an inversion.
    """
    try:
        return str(st.get_option("theme.base") or "light").lower() == "dark"
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Cached queries. Each one is a thin wrapper; the SQL is in nrl.queries.
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def seasons() -> pd.DataFrame:
    return q.seasons(connection())


@st.cache_data(show_spinner=False)
def clubs(active_only: bool = False) -> pd.DataFrame:
    return q.clubs(connection(), active_only=active_only)


@st.cache_data(show_spinner=False)
def ladder(season: int, season_slug: str | None = None,
           points_per_win: int = 2, up_to_round: int | None = None
           ) -> pd.DataFrame:
    return q.ladder(connection(), season, season_slug,
                    points_per_win=points_per_win, up_to_round=up_to_round)


@st.cache_data(show_spinner=False)
def season_results(season: int, season_slug: str | None = None,
                   model: str | None = None) -> pd.DataFrame:
    return q.season_results(connection(), season, season_slug, model)


@st.cache_data(show_spinner=False)
def available_models() -> list[str]:
    return q.available_models(connection())


@st.cache_data(show_spinner=False)
def recent_form(season: int, last_n: int = 5) -> pd.DataFrame:
    return q.recent_form(connection(), season, last_n)


@st.cache_data(show_spinner=False)
def club_seasons(club_id: str, roll_up: bool = False) -> pd.DataFrame:
    return q.club_seasons(connection(), club_id, roll_up=roll_up)


@st.cache_data(show_spinner=False)
def head_to_head(club_a: str, club_b: str) -> pd.DataFrame:
    return q.head_to_head(connection(), club_a, club_b)


@st.cache_data(show_spinner=False)
def head_to_head_summary(club_a: str, club_b: str) -> pd.DataFrame:
    return q.head_to_head_summary(connection(), club_a, club_b)


@st.cache_data(show_spinner=False)
def rating_timeline(club_ids: tuple[str, ...], model: str = "elo") -> pd.DataFrame:
    return q.rating_timeline(connection(), list(club_ids), model)


@st.cache_data(show_spinner=False)
def peak_ratings(model: str = "elo", top: int = 20) -> pd.DataFrame:
    return q.peak_ratings(connection(), model, top)


@st.cache_data(show_spinner=False)
def biggest_upsets(top: int = 20, model: str = "elo") -> pd.DataFrame:
    return q.biggest_upsets(connection(), top, model)


@st.cache_data(show_spinner=False)
def model_predictions(from_season: int | None = None) -> pd.DataFrame:
    return q.model_predictions(connection(), from_season)


@st.cache_data(show_spinner=False)
def model_scorecard(from_season: int | None = None,
                    to_season: int | None = None) -> pd.DataFrame:
    return q.model_scorecard(connection(), from_season, to_season)


@st.cache_data(show_spinner=False)
def model_calibration(from_season: int | None = None,
                      to_season: int | None = None) -> pd.DataFrame:
    return q.model_calibration(connection(), from_season, to_season)


@st.cache_data(show_spinner=False)
def model_skill_by_season(from_season: int | None = None) -> pd.DataFrame:
    return q.model_skill_by_season(connection(), from_season)


@st.cache_data(show_spinner=False)
def predict_match(home_club_id: str, away_club_id: str,
                  neutral: bool = False) -> dict:
    return q.predict_match(connection(), home_club_id, away_club_id, neutral)


@st.cache_data(show_spinner=False)
def season_predictability() -> pd.DataFrame:
    return q.season_predictability(connection())


@st.cache_data(show_spinner=False)
def home_advantage_history() -> pd.DataFrame:
    return q.home_advantage_history(connection())


@st.cache_data(show_spinner=False)
def records(top: int = 10) -> dict[str, pd.DataFrame]:
    return q.records(connection(), top)


@st.cache_data(show_spinner=False)
def ladder_progression(season: int, season_slug: str | None = None,
                       points_per_win: int = 2) -> pd.DataFrame:
    return q.ladder_progression(connection(), season, season_slug,
                                points_per_win=points_per_win)


@st.cache_data(show_spinner=False)
def season_highlights(season: int, season_slug: str | None = None,
                      round_number: int | None = None) -> pd.DataFrame:
    return q.season_highlights(connection(), season, season_slug,
                               round_number)


@st.cache_data(show_spinner=False)
def scorigami(from_season: int | None = None,
              to_season: int | None = None) -> pd.DataFrame:
    return q.scorigami(connection(), from_season, to_season)


@st.cache_data(show_spinner=False)
def scorigami_gaps(from_season: int | None = None,
                   to_season: int | None = None,
                   max_score: int | None = None) -> pd.DataFrame:
    return q.scorigami_gaps(scorigami(from_season, to_season), max_score)


@st.cache_data(show_spinner=False)
def scorigami_saturation() -> pd.DataFrame:
    return q.scorigami_saturation(connection())


@st.cache_data(show_spinner=False)
def scorigami_parity() -> pd.DataFrame:
    return q.scorigami_parity(connection())


@st.cache_data(show_spinner=False)
def scorigami_facts() -> dict:
    return q.scorigami_facts(connection())


@st.cache_data(show_spinner=False)
def premierships(season: int | None = None) -> pd.DataFrame:
    return q.premierships(connection(), season)


@st.cache_data(show_spinner=False)
def honour_roll(roll_up: bool = False) -> pd.DataFrame:
    return q.honour_roll(connection(), roll_up=roll_up)


@st.cache_data(show_spinner=False)
def season_honours(season: int) -> dict:
    return q.season_honours(connection(), season)


@st.cache_data(show_spinner=False)
def balance_and_skill() -> pd.DataFrame:
    """Competitive balance beside model skill, one row per season.

    Balance comes from `nrl.transform.competitive_balance`, which uses
    results alone -- no model, no parameter -- so pairing it with skill is
    not circular.
    """
    from nrl.transform import competitive_balance

    con = connection()
    team_match = con.execute("SELECT * FROM fct_team_match").df()
    balance = competitive_balance(team_match)
    skill = q.season_predictability(con)
    return balance.merge(skill, on="season", how="inner")


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def club_picker(label: str, default: str | None = None,
                key: str | None = None, active_only: bool = False) -> str:
    """A club select box that returns a club_id, not a name."""
    options = clubs(active_only=active_only)
    names = options["club_name"].tolist()
    ids = options["club_id"].tolist()
    index = ids.index(default) if default in ids else 0
    chosen = st.selectbox(label, names, index=index, key=key)
    return ids[names.index(chosen)]


def latest_complete_season() -> int:
    """The most recent season with results, ignoring future fixtures."""
    table = seasons()
    played = table[table["matches"].fillna(0) > 0]
    return int(played["year"].max()) if not played.empty else int(table["year"].max())
