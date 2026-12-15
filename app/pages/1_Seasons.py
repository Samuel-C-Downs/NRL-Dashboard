"""Any season, 1908 to now: ladder, progression, results, highlights.

One page rather than two. "This season" and "some other season" are the same
question with a different filter, and splitting them meant two copies of the
ladder, two copies of the results table, and a current-season page that
would quietly rot every January. The current season is the default here, and
the blocks that only make sense for a live season -- form, what is left to
play -- appear when the season is actually live.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import bootstrap  # noqa: F401  -- must precede any nrl import
import charts
import data as app_data
import explain
import tables
from nrl.queries import PROGRESSION_METRICS

st.set_page_config(page_title="Seasons", page_icon="🏉", layout="wide")

ready, message = app_data.warehouse_ready()
if not ready:
    st.warning(message)
    st.stop()

dark = app_data.dark_mode()
seasons = app_data.seasons()
current = app_data.latest_complete_season()

st.title("Seasons")
explain.render(explain.PAGES["seasons"])

# --- pick a season --------------------------------------------------------

options = {f"{int(r.year)} — {r.title or r.season_slug}": r
           for r in seasons.sort_values("year", ascending=False)
                           .itertuples(index=False)}
default = next((i for i, r in enumerate(options.values())
                if int(r.year) == current), 0)
choice = st.selectbox("Season", list(options), index=default)
row = options[choice]
season, slug = int(row.year), row.season_slug
is_current = season == current

if bool(row.is_split_season):
    st.info(
        "1997 ran two parallel premierships — the ARL and Super League — so "
        "this year has two seasons rather than one. Each is shown on its own, "
        "and both premierships count."
    )

ladder = app_data.ladder(season, slug)
if ladder.empty:
    st.info(f"No results recorded for {choice}.")
    st.stop()

honours = app_data.season_honours(season)

# --- the headline ---------------------------------------------------------

cols = st.columns(5)
cols[0].metric("Matches", f"{int(row.matches or 0):,}")
cols[1].metric("Clubs", int(row.clubs or 0))
cols[2].metric("Rounds", int(row.rounds) if row.rounds else "—")
cols[3].metric("Total crowd",
               f"{int(row.total_attendance):,}" if row.total_attendance
               else "—")
premier_name = next(
    (r.club_name for r in ladder.itertuples(index=False)
     if r.club_id == honours.get("premier")), None)
cols[4].metric("Premier", premier_name or "—")

if honours.get("status") == "stripped":
    st.warning(
        f"No premiership is recorded for {season}. "
        + (honours.get("note") or "").split(" RESOLVED")[0]
    )

max_round = int(row.rounds) if row.rounds else 1

tab_ladder, tab_progress, tab_results, tab_high = st.tabs(
    ["Ladder", "Progression", "Results", "Highlights"])

# --- ladder ---------------------------------------------------------------

with tab_ladder:
    up_to = (st.slider("Ladder after round", 1, max_round, max_round,
                       key="ladder_round")
             if max_round > 1 else None)
    at_round = app_data.ladder(season, slug, up_to_round=up_to)

    # The honour markers describe the finished season, so they only belong
    # on the finished ladder -- showing a premier's star on the round-6
    # ladder would be claiming something that had not happened yet.
    final_ladder = up_to is None or up_to >= max_round
    marks = honours if final_ladder else {}

    left, right = st.columns([3, 2])
    with left:
        st.dataframe(
            tables.style_ladder(
                at_round, marks, dark,
                columns=["club_name", "played", "wins", "draws", "losses",
                         "points_for", "points_against", "differential",
                         "competition_points"]),
            width="stretch", hide_index=True,
            height=38 + 35 * len(at_round),
            column_config={
                "honour": st.column_config.TextColumn("", width="small"),
                "club_name": "Club",
                "played": st.column_config.NumberColumn("P", format="%d"),
                "wins": st.column_config.NumberColumn("W", format="%d"),
                "draws": st.column_config.NumberColumn("D", format="%d"),
                "losses": st.column_config.NumberColumn("L", format="%d"),
                "points_for": st.column_config.NumberColumn("F", format="%d"),
                "points_against": st.column_config.NumberColumn(
                    "A", format="%d"),
                "differential": st.column_config.NumberColumn(
                    "PD", format="%+d"),
                "competition_points": st.column_config.NumberColumn(
                    "Pts", format="%d"),
            },
        )
        if final_ladder and any(honours.values()):
            st.caption(tables.LEGEND)
    with right:
        st.plotly_chart(charts.ladder_bar(at_round, dark),
                        width="stretch", theme=None)

    st.caption(
        "Finals are excluded — they decide the premiership, not the ladder. "
        "Competition points are shown on the modern 2-1-0 scale for "
        "comparability, so a historical ladder here may not match the one "
        "published at the time."
    )

    if is_current:
        st.divider()
        st.subheader("Form")
        last_n = st.slider("Matches to include", 3, 10, 5)
        form = app_data.recent_form(season, last_n)
        st.dataframe(
            form[["club_name", "form", "recent_wins", "recent_diff"]],
            width="stretch", hide_index=True,
            column_config={
                "club_name": "Club",
                "form": st.column_config.TextColumn(
                    f"Last {last_n}", help="Oldest on the left"),
                "recent_wins": st.column_config.NumberColumn("W", format="%d"),
                "recent_diff": st.column_config.NumberColumn(
                    "PD", format="%+d"),
            },
        )

# --- progression ----------------------------------------------------------

with tab_progress:
    progression = app_data.ladder_progression(season, slug)
    if progression.empty or progression["round_number"].nunique() < 2:
        st.info("This season has too few rounds to chart a progression.")
    else:
        picker, metric_col = st.columns([3, 2])
        with metric_col:
            metric = st.selectbox(
                "Measure", list(PROGRESSION_METRICS),
                format_func=lambda m: PROGRESSION_METRICS[m])
        with picker:
            names = (progression[["club_id", "short_name"]]
                     .drop_duplicates().sort_values("short_name"))
            label_of = dict(zip(names["club_id"], names["short_name"]))
            default_picks = [c for c in (honours.get("premier"),
                                         honours.get("minor_premier"))
                             if c in label_of][:2]
            picked = st.multiselect(
                "Highlight up to four clubs", names["club_id"].tolist(),
                default=default_picks,
                format_func=lambda c: label_of[c],
                max_selections=charts.DIRECT_LABEL_LIMIT)

        st.plotly_chart(
            charts.progression_chart(progression, dark,
                                     highlight=tuple(picked), value=metric,
                                     y_title=PROGRESSION_METRICS[metric]),
            width="stretch", theme=None)
        st.caption(
            "Every club is drawn; the ones you pick are drawn over the top. "
            "A club with a bye carries its total forward rather than "
            "breaking the line. Ladder position uses the modern tiebreak."
        )

# --- results --------------------------------------------------------------

with tab_results:
    models = app_data.available_models()
    model = None
    if models:
        model = st.selectbox(
            "Show what a model predicted", ["None"] + models,
            format_func=lambda m: m.replace("_", " ").title(),
            help="Every rating is backward-looking: the rating going into a "
                 "match never sees that match.")
        model = None if model == "None" else model
    results = app_data.season_results(season, slug, model)
    scope = st.radio("Show", ["All matches", "Regular season", "Finals"],
                     horizontal=True, label_visibility="collapsed")
    if scope == "Finals":
        results = results[results["is_finals"].fillna(False)]
    elif scope == "Regular season":
        results = results[~results["is_finals"].fillna(False)]

    rounds = ["Every round"] + [
        str(r) for r in sorted(results["round_label"].dropna().unique(),
                               key=lambda r: str(r))]
    if len(rounds) > 2:
        pick = st.selectbox("Round", rounds)
        if pick != "Every round":
            results = results[results["round_label"].eq(pick)]

    if results.empty:
        st.info("Nothing to show for that selection.")
    else:
        shown_columns = ["match_date", "round_label", "home", "home_score",
                         "away", "away_score", "venue_name", "attendance"]
        if model:
            display = results.copy()
            display["model_call"] = ""
            shown_columns += ["model_favourite", "model_confidence",
                              "model_call"]
        else:
            display = results

        st.dataframe(
            tables.style_results(display, dark, columns=shown_columns),
            width="stretch", hide_index=True,
            height=min(640, 38 + 35 * len(results)),
            column_config={
                # Formatted in the Styler, which overrides column_config.
                "match_date": "Date",
                "round_label": "Round",
                "home": "Home",
                "home_score": st.column_config.NumberColumn("", format="%d"),
                "away": "Away",
                "away_score": st.column_config.NumberColumn("", format="%d"),
                "venue_name": "Venue",
                "attendance": st.column_config.NumberColumn(
                    "Crowd", format="%d"),
                "model_favourite": "Model favoured",
                "model_confidence": st.column_config.TextColumn(
                    "Confidence",
                    help="How sure the model was about the side it named, "
                         "before kickoff."),
                "model_call": st.column_config.TextColumn("", width="small"),
            },
        )
        caption = ("The winning side is shaded and bolded. A draw shades "
                   "neither; eight played matches in the source have no "
                   "score recorded and shade neither either.")
        if model:
            hit = results["model_correct"].dropna()
            caption += (f"  \n{tables.PREDICTION_LEGEND}.")
            if not hit.empty:
                st.caption(
                    f"On this selection the model favoured the winner in "
                    f"**{hit.mean():.1%}** of {len(hit):,} decided matches. "
                    f"A row-by-row tally is a blunt instrument though — how "
                    f"well calibrated the probabilities are is the better "
                    f"question, and that lives on the models page.")
        st.caption(caption)

# --- highlights -----------------------------------------------------------

with tab_high:
    pick_round = st.selectbox(
        "Scope", ["Whole season"] + [f"Round {r}" for r in
                                     range(1, max_round + 1)],
        key="highlight_scope")
    round_number = (None if pick_round == "Whole season"
                    else int(pick_round.split()[1]))

    highlights = app_data.season_highlights(season, slug, round_number)
    if highlights.empty:
        st.info("No completed matches in that scope.")
    else:
        for chunk in range(0, len(highlights), 3):
            block = highlights.iloc[chunk:chunk + 3]
            # Always three columns, so a short final row stays aligned with
            # the one above instead of stretching across the page.
            for col, item in zip(st.columns(3),
                                 block.itertuples(index=False)):
                with col:
                    st.caption(item.metric)
                    st.markdown(
                        f"**{item.home} {int(item.home_score)}** — "
                        f"**{int(item.away_score)} {item.away}**")
                    value = item.value
                    shown = ("—" if pd.isna(value) else f"{value:,.0f}")
                    st.markdown(f"{shown}{item.unit}")
                    when = pd.to_datetime(item.match_date).strftime("%d %b %Y")
                    where = item.venue_name or "unknown venue"
                    st.caption(f"{item.round_label} · {when} · {where}")
        st.caption(
            "The upset is the match the Elo ratings gave the winner the "
            "least chance of winning, so it reflects form going in rather "
            "than the scoreline."
        )
