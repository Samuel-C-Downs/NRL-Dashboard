"""The current season: ladder, form and results."""

from __future__ import annotations

import streamlit as st

import charts
import data as app_data

st.set_page_config(page_title="This Season", page_icon="🏉", layout="wide")

ready, message = app_data.warehouse_ready()
if not ready:
    st.warning(message)
    st.stop()

dark = app_data.dark_mode()
seasons = app_data.seasons()

st.title("This Season")

season = app_data.latest_complete_season()
row = seasons[seasons["year"].eq(season)].iloc[0]
st.caption(f"{row['title'] or season} — {int(row['matches'] or 0)} matches, "
           f"{int(row['clubs'] or 0)} clubs")

ladder = app_data.ladder(season)
if ladder.empty:
    st.info(f"No results yet for {season}.")
    st.stop()

tab_ladder, tab_form, tab_results = st.tabs(["Ladder", "Form", "Results"])

with tab_ladder:
    left, right = st.columns([2, 3])
    with left:
        st.dataframe(
            ladder[["club_name", "played", "wins", "draws", "losses",
                    "differential", "competition_points"]],
            use_container_width=True, hide_index=True,
            column_config={
                "club_name": "Club",
                "played": st.column_config.NumberColumn("P", format="%d"),
                "wins": st.column_config.NumberColumn("W", format="%d"),
                "draws": st.column_config.NumberColumn("D", format="%d"),
                "losses": st.column_config.NumberColumn("L", format="%d"),
                "differential": st.column_config.NumberColumn("PD", format="%d"),
                "competition_points": st.column_config.NumberColumn(
                    "Pts", format="%d"),
            },
        )
    with right:
        st.plotly_chart(charts.ladder_bar(ladder, dark),
                        use_container_width=True, theme=None)
    st.caption(
        "Finals are excluded — they decide the premiership, not the ladder. "
        "Points are the modern 2-1-0 scale."
    )

with tab_form:
    last_n = st.slider("Matches to include", 3, 10, 5)
    form = app_data.recent_form(season, last_n)
    st.dataframe(
        form[["club_name", "form", "recent_wins", "recent_diff"]],
        use_container_width=True, hide_index=True,
        column_config={
            "club_name": "Club",
            "form": st.column_config.TextColumn(
                f"Last {last_n}", help="Oldest on the left"),
            "recent_wins": st.column_config.NumberColumn("W", format="%d"),
            "recent_diff": st.column_config.NumberColumn("PD", format="%d"),
        },
    )

with tab_results:
    results = app_data.season_results(season)
    show_finals = st.checkbox("Finals only", value=False)
    if show_finals:
        results = results[results["is_finals"]]
    st.dataframe(
        results[["match_date", "round_label", "home", "home_score",
                 "away", "away_score", "venue_name", "attendance"]],
        use_container_width=True, hide_index=True,
        column_config={
            "match_date": st.column_config.DateColumn("Date"),
            "round_label": "Round",
            "home": "Home",
            "home_score": st.column_config.NumberColumn("", format="%d"),
            "away": "Away",
            "away_score": st.column_config.NumberColumn("", format="%d"),
            "venue_name": "Venue",
            "attendance": st.column_config.NumberColumn(
                "Crowd", format="%d"),
        },
    )
