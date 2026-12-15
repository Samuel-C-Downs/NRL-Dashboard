"""NRL Dashboard -- entry point.

Run from the project root:

    streamlit run app/Home.py
"""

from __future__ import annotations

import streamlit as st

import bootstrap  # noqa: F401  -- must precede any nrl import
import charts
import data as app_data
import explain

st.set_page_config(page_title="NRL Dashboard", page_icon="🏉",
                   layout="wide", initial_sidebar_state="expanded")

ready, message = app_data.warehouse_ready()
if not ready:
    st.title("NRL Dashboard")
    st.warning(message)
    st.stop()

seasons = app_data.seasons()
clubs = app_data.clubs()
played = clubs[clubs["matches"] > 0]

st.title("NRL Dashboard")
st.caption(
    f"Every premiership match from {int(seasons['year'].min())} to "
    f"{int(seasons['year'].max())}, scraped from Rugby League Project and "
    f"modelled three different ways."
)

explain.render(explain.PROJECT)

first, second, third, fourth = st.columns(4)
first.metric("Seasons", f"{len(seasons):,}")
second.metric("Matches", f"{int(seasons['matches'].fillna(0).sum()):,}")
third.metric("Clubs", f"{len(played):,}")
fourth.metric("Competition eras", seasons["era"].nunique())

st.divider()

left, right = st.columns([3, 2])

with left:
    st.subheader("How predictable has each season been?")
    st.markdown(
        "Model skill against how evenly matched the clubs were. Balance is "
        "measured from results alone — no model involved — so the "
        "relationship is not circular. Skill tracks it closely: a season "
        "the ratings read badly is usually an even one rather than a "
        "failure of the ratings."
    )
    paired = app_data.balance_and_skill()
    if paired.empty:
        st.info("Run the model scripts to populate this chart.")
    else:
        st.plotly_chart(charts.balance_vs_skill(paired, app_data.dark_mode()),
                        width="stretch", theme=None)
        correlation = paired["noll_scully"].corr(paired["skill"])
        st.caption(
            f"Correlation across {len(paired)} seasons: r = "
            f"{correlation:+.2f}, so roughly "
            f"{100 * correlation ** 2:.0f}% of the variation in how well "
            f"the ratings predict a season is explained by how uneven the "
            f"clubs were."
        )
        with st.expander("The numbers"):
            st.dataframe(
                paired[["season", "matches", "clubs", "noll_scully",
                        "home_win_rate", "brier", "skill"]],
                width="stretch", hide_index=True)

with right:
    st.subheader("Longest-running clubs")
    st.dataframe(
        played[["club_name", "first_season", "last_season", "matches",
                "wins", "losses"]].head(12),
        width="stretch", hide_index=True,
        column_config={
            "club_name": "Club",
            "first_season": st.column_config.NumberColumn("From", format="%d"),
            "last_season": st.column_config.NumberColumn("To", format="%d"),
            "matches": st.column_config.NumberColumn("Played", format="%d"),
            "wins": st.column_config.NumberColumn("Won", format="%d"),
            "losses": st.column_config.NumberColumn("Lost", format="%d"),
        },
    )

st.divider()
st.subheader("What's in here")
st.markdown(
    """
    - **This Season** — ladder, form guide and results for the current year
    - **Season Explorer** — any season back to 1908, with the ladder as it
      stood after any round
    - **Club History** — one club across its whole existence, with the option
      to include predecessor clubs where the lineage was judged continuous
    - **Head to Head** — any two clubs, all time
    - **Ratings** — three models compared, and their calibration

    Three models run over the same matches. **Elo** is the familiar one.
    **Attack/defence** splits strength in two, so the best defensive season
    in the sport's history is answerable. The **score model** is fitted
    rather than updated and produces full score distributions — the chance
    of a draw, or of a win by 13 or more.
    """
)
