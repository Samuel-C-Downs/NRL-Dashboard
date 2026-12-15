"""Three models, and how well they actually do.

The project fits three: Elo on results alone, an additive attack/defence
rating in points, and a Dixon-Coles-style score model that predicts each
side's score and derives the rest. This page grades them, shows where the
differences come from, and lets you point them at a fixture.

Every number here is out of sample. Each model's rating going into a match
never sees that match, so a scorecard over any window is a record of
predictions made before the fact, not a fit statistic.

The one thing worth understanding before reading any of it: **accuracy is
the weakest measure on the page.** A model that calls more winners can
still be worse, because accuracy ignores how confident it was. The Brier
score and its decomposition are what separate the three.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import bootstrap  # noqa: F401  -- must precede any nrl import
import charts
import data as app_data
import explain

st.set_page_config(page_title="Models", page_icon="🏉", layout="wide")

ready, message = app_data.warehouse_ready()
if not ready:
    st.warning(message)
    st.stop()

dark = app_data.dark_mode()
seasons = app_data.seasons()
latest = app_data.latest_complete_season()
earliest = int(seasons["year"].min())

st.title("Models")
st.caption(
    "Three ways of predicting a rugby league match, scored against what "
    "actually happened. Every prediction was made before its match."
)

explain.render(explain.PAGES["models"])

tab_how, tab_score, tab_where, tab_predict = st.tabs(
    ["How they work", "How good are they", "Where skill comes from",
     "Predict a match"])

# --- how they work --------------------------------------------------------

with tab_how:
    st.markdown(
        "Three models, deliberately different. Each sees less than you "
        "might expect, and what each one cannot see is as much the point "
        "as what it can."
    )
    for key in ("elo", "attack_defence", "score_model"):
        item = explain.MODELS[key]
        st.subheader(item.title)
        explain.render(item)
    st.divider()
    st.subheader(explain.SCORING.title)
    explain.render(explain.SCORING)

# --- scorecard ------------------------------------------------------------

with tab_score:
    window = st.slider(
        "Seasons to score", earliest, latest, (1930, latest),
        help="The first decades are burn-in: clubs are still being seeded "
             "and every rating sits near its starting value, so scoring "
             "them flatters nothing and tells you little.")
    card = app_data.model_scorecard(*window)

    if card.empty:
        st.info("No model predictions loaded. Run the model scripts first.")
        st.stop()

    best = card.iloc[0]
    st.markdown(
        f"Over **{int(best['matches']):,} matches** from "
        f"{window[0]} to {window[1]}, **{best['label']}** has the lowest "
        f"Brier score. Every model is scored on the same matches — the "
        f"score model needs a fitting window before it can say anything, "
        f"and grading it only on the matches it reached would hand it the "
        f"easier half of the history."
    )

    # accuracy is a proportion; Streamlit's "%.1f%%" only appends the sign
    # and would render 0.67 as "0.7%".
    shown = card.assign(accuracy=card["accuracy"] * 100)
    st.dataframe(
        shown[["label", "matches", "brier", "skill", "accuracy",
               "reliability", "resolution"]],
        width="stretch", hide_index=True,
        column_config={
            "label": "Model",
            "matches": st.column_config.NumberColumn("Matches", format="%d"),
            "brier": st.column_config.NumberColumn(
                "Brier", format="%.5f",
                help="Mean squared error of the probability. Lower is "
                     "better. A coin toss scores 0.25."),
            "skill": st.column_config.NumberColumn(
                "Skill", format="%.4f",
                help="How much of the base rate's error the model removes. "
                     "0 is no better than always predicting the average."),
            "accuracy": st.column_config.NumberColumn(
                "Called the winner", format="%.1f%%",
                help="The weakest measure here: it ignores confidence."),
            "reliability": st.column_config.NumberColumn(
                "Reliability", format="%.5f",
                help="Calibration error. Lower is better — this is the "
                     "part that punishes overconfidence."),
            "resolution": st.column_config.NumberColumn(
                "Resolution", format="%.5f",
                help="How far predictions move from the base rate. Higher "
                     "is better — this is the part that rewards a model "
                     "for separating good teams from bad."),
        },
    )
    with st.expander("What these columns mean"):
        for key in ("brier", "skill", "accuracy", "reliability",
                    "resolution"):
            item = explain.METRICS[key]
            st.markdown(f"**{item.title}** — {item.plain}")
            st.caption(item.detail)

    st.caption(
        "**brier = reliability − resolution + uncertainty.** Uncertainty is "
        f"{best['uncertainty']:.5f} for every model — it is a property of "
        "the outcomes, not of any model, and nothing can improve it. So a "
        "model wins either by being better calibrated or by being more "
        "decisive. The split is computed over ten probability bins, so it "
        "reconstructs the Brier to within "
        f"{card['decomposition_error'].max():.4f} rather than exactly."
    )

    st.subheader("Calibration")
    st.plotly_chart(
        charts.calibration_chart(app_data.model_calibration(*window), dark),
        width="stretch", theme=None)
    st.caption(
        "In the matches a model gave a 70% chance, did the favourite win "
        "about 70% of the time? Points above the diagonal mean the outcome "
        "happened more often than predicted, below it less. Marker size is "
        "how many matches sit behind the point — a bucket of thirty says "
        "far less than one of three thousand."
    )

# --- where skill comes from ----------------------------------------------

with tab_where:
    skill = app_data.model_skill_by_season(1930)
    if not skill.empty:
        st.subheader("Skill, season by season")
        st.plotly_chart(
            charts.rating_timeline(skill, dark, value="skill", label="model",
                                   y_title="Skill", hover_format=".3f"),
            width="stretch", theme=None)
        st.caption(
            "Skill is measured against a base rate recomputed for each "
            "season, so a season where the model reads badly is not "
            "automatically a season where it failed."
        )

    st.subheader("It is mostly the competition, not the model")
    balance = app_data.balance_and_skill()
    if not balance.empty:
        correlation = balance["noll_scully"].corr(balance["skill"])
        left, right = st.columns([3, 2])
        with left:
            st.plotly_chart(charts.balance_vs_skill(balance, dark),
                            width="stretch", theme=None)
        with right:
            st.metric("Correlation", f"{correlation:.2f}",
                      help="Between competitive imbalance and model skill.")
            st.markdown(
                "Noll-Scully is the standard competitive-balance measure in "
                "sports economics: the spread of win rates divided by the "
                "spread you would get if every match were a coin toss. "
                "**1.0 means a completely random competition.**\n\n"
                "It uses results alone — no model and no parameter — so "
                "pairing it with model skill is not circular.\n\n"
                f"At r = {correlation:.2f}, most of the variation in how "
                "well the models read a season is the season, not the "
                "model. An even year is genuinely harder to predict. This "
                "is the answer to whether the six-again rule broke the "
                "models: it did not, it made the competition more even."
            )

    st.subheader("Home advantage has been shrinking")
    home = app_data.home_advantage_history()
    if not home.empty:
        st.plotly_chart(charts.home_advantage_chart(home, dark),
                        width="stretch", theme=None)
        st.caption(
            "Both series are in rating points, which is the only reason "
            "they share a chart. The model uses a lagged estimate rather "
            "than the season's own, because a season's home advantage is "
            "not knowable until it has been played."
        )

# --- predict a match ------------------------------------------------------

with tab_predict:
    st.caption(
        "Each model's own formula, with its parameters read back from the "
        "warehouse — not a simplified restatement. Ratings are as at each "
        "club's most recent match, so this is current form rather than a "
        "prediction as at a date."
    )
    # Both pickers defaulting to the first club opened the tab on "pick two
    # different clubs" rather than on a prediction.
    active = app_data.clubs(active_only=True)["club_id"].tolist()
    picks = st.columns([2, 2, 1])
    with picks[0]:
        home_club = app_data.club_picker("Home", key="pred_home",
                                         active_only=True,
                                         default=active[0] if active else None)
    with picks[1]:
        away_club = app_data.club_picker("Away", key="pred_away",
                                         active_only=True,
                                         default=active[1] if len(active) > 1
                                         else None)
    with picks[2]:
        neutral = st.toggle("Neutral venue")

    if home_club == away_club:
        st.info("Pick two different clubs.")
    else:
        result = app_data.predict_match(home_club, away_club, neutral)
        if not result["models"]:
            st.info("Neither club has a rating in the loaded models.")
        else:
            names = dict(zip(app_data.clubs()["club_id"],
                             app_data.clubs()["club_name"]))
            cols = st.columns(len(result["models"]))
            for col, model in zip(cols, result["models"].values()):
                with col:
                    st.caption(model["label"])
                    st.metric(names.get(home_club, home_club),
                              f"{model['p_home']:.0%}")
                    st.caption(model["detail"])

            if result.get("margin") is not None:
                st.subheader("Margin")
                expected = result.get("expected_score")
                if expected:
                    st.caption(
                        f"The score model expects "
                        f"**{names.get(home_club, home_club)} "
                        f"{expected[0]:.1f} – {expected[1]:.1f} "
                        f"{names.get(away_club, away_club)}**. It is the "
                        "only one of the three that predicts a score, so "
                        "it is the only one that can give a distribution "
                        "rather than a single probability."
                    )
                st.plotly_chart(charts.margin_chart(result["margin"], dark),
                                width="stretch", theme=None)
                st.caption(
                    "A positive margin is a home win. The spread is wide "
                    "because rugby league is: even a strong favourite "
                    "loses often enough that a confident prediction of the "
                    "exact margin would be dishonest."
                )

            st.caption(
                "Where the models disagree, the disagreement is the "
                "interesting part — they are reading different things. "
                "Elo sees only who beat whom; attack/defence sees points "
                "scored and conceded; the score model fits each side's "
                "scoring rate separately."
            )
