"""Any season back to 1908, with the ladder rewound to any round."""

from __future__ import annotations

import streamlit as st

import charts
import data as app_data

st.set_page_config(page_title="Season Explorer", page_icon="🏉", layout="wide")

ready, message = app_data.warehouse_ready()
if not ready:
    st.warning(message)
    st.stop()

dark = app_data.dark_mode()
seasons = app_data.seasons()

st.title("Season Explorer")

labels = {f"{int(r.year)} — {r.title or r.season_slug}": r
          for r in seasons.itertuples(index=False)}
choice = st.selectbox("Season", list(labels))
row = labels[choice]
season, slug = int(row.year), row.season_slug

if bool(row.is_split_season):
    st.info(
        "1997 ran two parallel premierships — the ARL and Super League — so "
        "this year has two seasons rather than one. Each is shown on its own."
    )

first, second, third, fourth = st.columns(4)
first.metric("Matches", f"{int(row.matches or 0):,}")
second.metric("Clubs", int(row.clubs or 0))
third.metric("Rounds", int(row.rounds) if row.rounds else "—")
fourth.metric("Total crowd",
              f"{int(row.total_attendance):,}" if row.total_attendance else "—")

max_round = int(row.rounds) if row.rounds else 1
up_to = st.slider("Ladder after round", 1, max_round, max_round) \
    if max_round > 1 else None

ladder = app_data.ladder(season, slug, up_to_round=up_to)
if ladder.empty:
    st.info("No results recorded for this season.")
    st.stop()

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
    "Competition points are shown on the modern 2-1-0 scale for "
    "comparability; earlier eras used other scales, so a historical ladder "
    "here may not match the one published at the time."
)

st.divider()
st.subheader("Results")
results = app_data.season_results(season, slug)
st.dataframe(
    results[["match_date", "round_label", "home", "home_score", "away",
             "away_score", "margin", "venue_name", "attendance"]],
    use_container_width=True, hide_index=True,
    column_config={
        "match_date": st.column_config.DateColumn("Date"),
        "round_label": "Round",
        "home": "Home",
        "home_score": st.column_config.NumberColumn("", format="%d"),
        "away": "Away",
        "away_score": st.column_config.NumberColumn("", format="%d"),
        "margin": st.column_config.NumberColumn("Margin", format="%+d"),
        "venue_name": "Venue",
        "attendance": st.column_config.NumberColumn("Crowd", format="%d"),
    },
)
