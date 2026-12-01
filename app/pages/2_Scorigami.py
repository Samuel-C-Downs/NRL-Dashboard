"""Every scoreline the game has produced, and the ones it never has.

A scorigami is a scoreline that has never happened before. The grid is the
whole history in one picture: each cell is a scoreline, its shade is how
often it has been played, and the gaps are the scores no NRL match has ever
finished on.

Two choices worth stating, because both change what the picture says.

**Winner-loser, not home-away.** 24-12 and 12-24 are the same scoreline. A
home-away grid splits them, halving every count and doubling the apparent
number of distinct scores. Here the winner's score is always the vertical
axis, nothing sits above the diagonal, and draws sit on it.

**A gap is not a pale cell.** A scoreline that has never happened is left
as background rather than coloured in at the lightest step. "Never" and
"once" are different facts.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import charts
import data as app_data

st.set_page_config(page_title="Scorigami", page_icon="🏉", layout="wide")

ready, message = app_data.warehouse_ready()
if not ready:
    st.warning(message)
    st.stop()

dark = app_data.dark_mode()

st.title("Scorigami")
st.caption(
    "A scoreline no NRL, NSWRFL or ARL match had ever finished on before. "
    "Winner's score against loser's, so 24–12 and 12–24 are one scoreline."
)

facts = app_data.scorigami_facts()
if not facts:
    st.info("No completed matches with scores recorded.")
    st.stop()


def scoreline(row) -> str:
    return f"{int(row.winner_score)}–{int(row.loser_score)}"


all_gaps = app_data.scorigami_gaps()

cols = st.columns(5)
cols[0].metric("Distinct scorelines", f"{facts['unique_scorelines']:,}")
cols[1].metric("Never played", f"{len(all_gaps):,}",
               help="Winner-loser pairs inside the same triangle the grid "
                    "draws that no match has ever finished on.")
cols[2].metric("Seen exactly once", f"{facts['once_only']:,}",
               help="A scoreline one match has ever finished on.")
cols[3].metric("Most recent scorigami", scoreline(facts["newest"]),
               help=f"{facts['newest'].first_winner} v "
                    f"{facts['newest'].first_loser}, "
                    f"{pd.to_datetime(facts['newest'].first_date):%d %b %Y}")
cols[4].metric("Most played", scoreline(facts["commonest"]),
               help=f"{int(facts['commonest'].occurrences):,} matches")

# --- the grid -------------------------------------------------------------

seasons = app_data.seasons()
first, last = int(seasons["year"].min()), int(app_data.latest_complete_season())

era = st.radio(
    "Scoring era",
    ["All time", "Four-point try (1983–)", "Three-point try (–1982)"],
    horizontal=True,
    help="A try went from 3 points to 4 in 1983 and a field goal from 2 to "
         "1 in 1971. The grid stripes after 1983 because almost every score "
         "is then built from fours and twos.",
)
bounds = {"All time": (None, None),
          "Four-point try (1983–)": (1983, None),
          "Three-point try (–1982)": (None, 1982)}[era]

grid = app_data.scorigami(*bounds)

controls = st.columns([2, 3])
with controls[0]:
    show_gaps = st.toggle("Shade what has never happened", value=True)
with controls[1]:
    ceiling = int(grid["winner_score"].max())
    max_score = st.slider(
        "Winning scores up to", 20, ceiling, ceiling,
        help="The high corner is sparse by nature — nobody has scored 86 "
             "against 61. Pulling this in concentrates on the range most "
             "matches actually finish in.")

gaps = app_data.scorigami_gaps(*bounds, max_score) if show_gaps else None
st.plotly_chart(
    charts.scorigami_grid(grid, dark, gaps=gaps, max_score=max_score),
    width="stretch", theme=None)

legend = ("Blue is how often a scoreline has been played, log-scaled — "
          "counts run from one to several hundred and a linear ramp would "
          "put almost every cell in the palest step.")
if show_gaps:
    legend += (" Sand is a scoreline that has never happened: a hue of its "
               "own rather than the palest blue, because *never* and "
               "*once* should not look like neighbours.")
st.caption(
    f"{len(grid):,} distinct scorelines in this era, from "
    f"{int(grid['occurrences'].sum()):,} matches. {legend}"
)

# --- the striping ---------------------------------------------------------

st.subheader("Why the grid stripes")
parity = app_data.scorigami_parity()
left, right = st.columns([2, 3])
with left:
    st.dataframe(
        parity.assign(even_share=(parity["even_share"] * 100).round(1)),
        width="stretch", hide_index=True,
        column_config={
            "era": "Era",
            "first_season": st.column_config.NumberColumn("From",
                                                          format="%d"),
            "last_season": st.column_config.NumberColumn("To", format="%d"),
            "scores": st.column_config.NumberColumn("Scores", format="%d"),
            "even_share": st.column_config.NumberColumn("Even %",
                                                        format="%.1f"),
        },
    )
with right:
    st.markdown(
        "A try has been worth **four points since 1983**, and a goal has "
        "always been two. A field goal went from two points to **one in "
        "1971**, and back to two from 2021 beyond forty metres.\n\n"
        "So since 1983 a score is almost always fours and twos added up, "
        "which lands on an even number. An odd score needs a field goal. "
        "Before 1983 a three-point try made odd scores ordinary — which is "
        "why the older grid fills in evenly and the modern one stripes."
    )

# --- saturation -----------------------------------------------------------

st.subheader("Count of Scorigami's Observed Over Time")
saturation = app_data.scorigami_saturation()
tab_total, tab_rate = st.tabs(["Running total", "New per season"])
with tab_total:
    st.plotly_chart(charts.scorigami_saturation(saturation, dark),
                    width="stretch", theme=None)
with tab_rate:
    st.plotly_chart(charts.scorigami_new_per_season(saturation, dark),
                    width="stretch", theme=None)
st.caption(
    "Early seasons produced a new scoreline almost every week because "
    "every scoreline was new. The curve flattens as the plausible ones get "
    "used up — a scorigami now needs an unusual score, not just a match."
)

# --- what has never happened ----------------------------------------------

# st.subheader("Scorelines that have never happened")
# near = app_data.scorigami_gaps(*bounds, 60)
# if near.empty:
#     st.info("Every scoreline in this range has been played at least once.")
# else:
#     st.caption(
#         f"{len(near):,} of them with a winning score of 60 or less, "
#         "ordered by total points — the lowest-scoring gaps are the "
#         "surprising ones, since a gap at 88–74 only means *not yet*."
#     )
#     near = near.head(40).copy()
#     near["scoreline"] = (near["winner_score"].astype(str) + "–"
#                          + near["loser_score"].astype(str))
#     st.dataframe(
#         near[["scoreline", "total_points", "margin"]],
#         width="stretch", hide_index=True, height=320,
#         column_config={
#             "scoreline": "Never played",
#             "total_points": st.column_config.NumberColumn("Total",
#                                                           format="%d"),
#             "margin": st.column_config.NumberColumn("Margin", format="%d"),
#         },
#     )

# --- the long tail --------------------------------------------------------

st.subheader("Scorelines seen once")
once = grid[grid["occurrences"].eq(1)].copy()
if once.empty:
    st.info("Every scoreline in this era has happened more than once.")
else:
    once["scoreline"] = (once["winner_score"].astype(int).astype(str) + "–"
                         + once["loser_score"].astype(int).astype(str))
    newest_first = st.toggle("Most recent first", value=True)
    once = once.sort_values("first_date", ascending=not newest_first)
    st.dataframe(
        once[["scoreline", "first_date", "first_winner", "first_loser",
              "first_season", "total_points", "margin"]],
        width="stretch", hide_index=True, height=420,
        column_config={
            "scoreline": "Score",
            "first_date": st.column_config.DateColumn("When",
                                                      format="DD MMM YYYY"),
            "first_winner": "Winner",
            "first_loser": "Loser",
            "first_season": st.column_config.NumberColumn("Season",
                                                          format="%d"),
            "total_points": st.column_config.NumberColumn("Total",
                                                          format="%d"),
            "margin": st.column_config.NumberColumn("Margin", format="%d"),
        },
    )
    st.caption(
        f"{len(once):,} of the {len(grid):,} scorelines in this era have "
        "happened exactly once."
    )
