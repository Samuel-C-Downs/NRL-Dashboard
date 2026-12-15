"""The written explanations, kept as data rather than scattered through pages.

Two readers have to be served at once and they want different things. Someone
skimming a portfolio wants to know what a thing is and why it was worth doing,
in a sentence, without being handed a likelihood function. Someone who models
for a living wants the link function, the estimator, the regularisation and
the leakage controls, and will quite reasonably distrust anything that hides
them.

Writing for the midpoint serves neither: it reads as hand-waving to one and as
jargon to the other. So every explanation here comes in two layers --

    plain    a few sentences, no notation, no undefined terms
    detail   the specification, in an expander the reader opts into

-- and the page always shows the first and never forces the second.

Holding the text here rather than inline in the pages means it can be tested.
The tests that matter are the ones tying copy to code: every model the
warehouse can load has an explanation, every column on the scorecard has one,
and the plain layer stays free of the terms it is supposed to avoid. Adding a
metric without explaining it then fails the suite instead of shipping an
unlabelled column.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Words the plain layer must not use. Not a style preference: each one is
# either undefined jargon or a term whose everyday meaning differs from its
# technical one, which is worse than jargon because the reader does not
# notice they have misunderstood.
JARGON = (
    "brier", "logit", "logistic", "poisson", "negative binomial", "glm",
    "irls", "ridge", "heteroscedastic", "overdispersion", "posterior",
    "prior", "maximum likelihood", "regularisation",
    "shrinkage", "link function", "residual", "quantile", "stochastic",
    "monotone", "decomposition", "calibration", "resolution", "reliability",
)


@dataclass(frozen=True)
class Explainer:
    """One idea, at two depths."""

    title: str
    plain: str
    detail: str
    caveats: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.plain.strip() or not self.detail.strip():
            raise ValueError(f"{self.title}: both layers are required")


# ---------------------------------------------------------------------------
# What the project is
# ---------------------------------------------------------------------------

PROJECT = Explainer(
    title="What this is",
    plain=(
        "Every premiership match in the history of Australian rugby league — "
        "the NSWRFL from 1908, the ARL, Super League's breakaway season and "
        "the NRL — collected from one source, cleaned, and used to answer "
        "questions about the game.\n\n"
        "Three different methods then try to predict match results, and are "
        "graded against what actually happened. None of them was told the "
        "result of a match before predicting it."
    ),
    detail=(
        "**Pipeline.** A bronze / silver / gold layout. Bronze is the raw "
        "HTML exactly as fetched, gzipped and never committed. Silver is "
        "typed, validated Parquet. Gold is a DuckDB warehouse plus the "
        "fitted model outputs. Each layer is rebuilt from the one below it, "
        "so a parsing fix never requires re-fetching.\n\n"
        "**Scraping.** The source is run by volunteers, so the crawler is "
        "sequential, rate-limited with jitter, honours `robots.txt`, "
        "identifies itself with a contact address, and caches completed "
        "seasons permanently. Re-running a full build issues almost no "
        "requests.\n\n"
        "**Identity.** Team slugs are season-scoped, so 52 of them resolve "
        "to 35 clubs. Two different questions are kept apart: which club "
        "played a match, and whose all-time record it belongs to. St George "
        "played the 1994 season; the Dragons inherit it. Wests Tigers "
        "inherit nothing, so Balmain's record stays Balmain's.\n\n"
        "**Validation.** Twelve checks run on every build with severity "
        "levels, and an ERROR returns a non-zero exit code so a broken "
        "parse cannot be published."
    ),
    caveats=(
        "Eight played matches in the source have no score recorded, and are "
        "excluded from anything that needs one rather than treated as 0–0.",
        "The 2020 season was shortened by COVID, so its per-season figures "
        "are not comparable with its neighbours.",
    ),
)


# ---------------------------------------------------------------------------
# The models
# ---------------------------------------------------------------------------

MODELS: dict[str, Explainer] = {
    "elo": Explainer(
        title="Elo",
        plain=(
            "Every club carries a single number. Beat a club rated above you "
            "and you gain a lot; lose to one rated below you and you lose a "
            "lot. The gap between two clubs' numbers is the prediction.\n\n"
            "It is the chess rating system, and it sees nothing but who beat "
            "whom — not the score, not the ladder, not who was injured."
        ),
        detail=(
            "Expected score for the home side:\n\n"
            "$$E_h = \\frac{1}{1 + 10^{-(R_h - R_a + H)/400}}$$\n\n"
            "updated after each match by $R \\leftarrow R + K\\,\\phi\\,"
            "(S - E)$ with $K = 12$ and $S \\in \\{0, \\tfrac12, 1\\}$.\n\n"
            "- **$\\phi$, the margin-of-victory multiplier**, scales the "
            "update by how emphatic the win was, with a dampener that grows "
            "with the rating gap. Without it a 50-point win over a weak side "
            "moves a rating as much as a genuine upset does.\n"
            "- **Season regression.** Ratings are pulled toward the mean "
            "between seasons, because squads turn over.\n"
            "- **$H$, home advantage**, is not a constant. It is estimated "
            "from a trailing window of completed seasons and *lagged*, so "
            "the value applied to a season is never estimated from that "
            "season's own results. Home advantage has roughly halved over "
            "the century, and a fixed value would misprice both ends."
        ),
        caveats=(
            "Sees results only. Two clubs that win the same number of "
            "matches against the same opposition are indistinguishable to "
            "it, however differently they got there.",
        ),
    ),
    "attack_defence": Explainer(
        title="Attack / defence",
        plain=(
            "Two numbers per club instead of one: roughly how many points "
            "they score, and how many they concede. A match is one club's "
            "attack against the other's defence, which gives an expected "
            "margin and from that a win probability.\n\n"
            "Unlike Elo it reads the scoreboard, so a side that wins "
            "narrowly every week is rated differently from one winning by "
            "forty."
        ),
        detail=(
            "Additive in points rather than multiplicative, so the ratings "
            "are directly readable:\n\n"
            "$$\\hat{p}_h = \\bar{p} + a_h - d_a + H/2, \\qquad "
            "\\hat{p}_a = \\bar{p} + a_a - d_h - H/2$$\n\n"
            "Each side's error updates both its own attack and its "
            "opponent's defence, at a learning rate of $0.06$, with ratings "
            "regressed 30% toward zero between seasons.\n\n"
            "- **$\\bar{p}$ is a trailing league scoring rate**, not a "
            "constant. Scoring has roughly doubled since 1908, so a fixed "
            "baseline would read every modern club as an attacking side.\n"
            "- **Win probability** is the normal CDF of the expected margin "
            "over a trailing margin spread, so the same expected margin is "
            "less decisive in a high-variance era.\n"
            "- Both the scoring rate and the spread are backward-looking, "
            "each with a test that corrupts future rows and asserts the "
            "estimate does not move."
        ),
        caveats=(
            "Points scored are a noisy signal of how good a side is. A "
            "late consolation try moves this model and changes nothing "
            "about who was better.",
        ),
    ),
    "score_model": Explainer(
        title="Score model",
        plain=(
            "Rather than predicting who wins, it predicts how many points "
            "each side scores, and works out everything else from there. "
            "That is why it is the only one that can show the full range of "
            "plausible margins rather than a single number.\n\n"
            "It is the approach used for football score prediction, adapted "
            "to a sport where scores are far higher."
        ),
        detail=(
            "A Dixon–Coles-style independent-scores model. Each side's score "
            "is drawn from a negative binomial with a log-linear mean:\n\n"
            "$$\\log \\mu_h = \\beta_0 + a_h + d_a + \\gamma/2, \\qquad "
            "\\log \\mu_a = \\beta_0 + a_a + d_h - \\gamma/2$$\n\n"
            "- **Fitted by ridge-regularised IRLS**, hand-rolled in numpy. "
            "The penalty is what keeps a club with four matches from "
            "acquiring an extreme coefficient.\n"
            "- **Negative binomial, not Poisson.** Rugby league scores are "
            "overdispersed — the variance exceeds the mean — and Poisson "
            "would produce intervals that are too narrow. The dispersion "
            "parameter is estimated from Pearson residuals.\n"
            "- **Refit every four rounds** on a trailing eight-season "
            "exponentially weighted window with a two-season half-life. "
            "Fitting once per season was one of two things that made an "
            "early version of this model lose badly to Elo.\n"
            "- **Club effects shrunk 0.80 toward zero at prediction time.** "
            "The fit describes the past; the prediction is about the "
            "future. This was the other thing.\n"
            "- Draw probability is explicit, so the win probability used "
            "for scoring is $P(\\text{home win}) + \\tfrac12 "
            "P(\\text{draw})$ — matching how a draw is scored everywhere "
            "else here. Omitting the draw mass put a uniform positive bias "
            "in every calibration bucket."
        ),
        caveats=(
            "Treats the two scores as independent given the club effects, "
            "which is not quite true — a blowout suppresses the loser's "
            "scoring in a way the model does not represent.",
            "Needs a fitting window before it can say anything, so it has "
            "no opinion on the earliest seasons.",
        ),
    ),
}


# ---------------------------------------------------------------------------
# How the models are graded
# ---------------------------------------------------------------------------

SCORING = Explainer(
    title="How the models are graded",
    plain=(
        "Counting how often a model picked the winner is the obvious test "
        "and a surprisingly poor one, because it ignores how sure the model "
        "was. Calling a 51% favourite correctly is barely an achievement; "
        "calling a 95% favourite wrong is a serious error. Both count the "
        "same on a tally of winners.\n\n"
        "So the models are graded on their probabilities, not their picks. "
        "The headline number rewards being right *and* being appropriately "
        "confident, and it is split into two parts: whether the "
        "probabilities can be taken at face value, and whether the model "
        "says anything decisive at all. A model can be perfectly honest and "
        "useless by predicting the long-run average every week."
    ),
    detail=(
        "**Brier score**, the mean squared error of the probability:\n\n"
        "$$B = \\frac{1}{n}\\sum (p_i - y_i)^2, \\qquad "
        "y_i \\in \\{0, \\tfrac12, 1\\}$$\n\n"
        "Lower is better; always predicting the base rate scores about "
        "0.25. A draw is scored as half a win, consistently everywhere.\n\n"
        "**Brier skill score** is $1 - B/B_{\\text{ref}}$ against the base "
        "rate, so 0 means no better than knowing nothing.\n\n"
        "**Murphy decomposition** splits it:\n\n"
        "$$B = \\text{reliability} - \\text{resolution} + "
        "\\text{uncertainty}$$\n\n"
        "- **Reliability** is calibration error — how far predicted "
        "probabilities sat from observed frequencies. Lower is better. This "
        "is the term overconfidence lands in.\n"
        "- **Resolution** is how far predictions move away from the base "
        "rate. Higher is better. It is what separates a model with an "
        "opinion from one hedging.\n"
        "- **Uncertainty** is a property of the outcomes alone, identical "
        "for every model, and nothing can improve it.\n\n"
        "A result worth knowing, and one this project got wrong before "
        "measuring it: **resolution is invariant to monotone "
        "recalibration.** Making a model more confident across the board "
        "cannot buy resolution — the entire cost lands in reliability. "
        "Stretching predictions by 2.5× here moved reliability from 0.00009 "
        "to 0.04051 while resolution went from 0.02891 to 0.02862."
    ),
    caveats=(
        "The decomposition is computed over ten probability bins, so it "
        "reconstructs the Brier score approximately rather than exactly.",
        "Every model is graded on matches all of them predicted. Scoring "
        "each on everything it managed would hand the model with the "
        "shortest history the easiest subset.",
        "Nothing here sees player data. Team lists are the obvious next "
        "signal and the current ceiling.",
    ),
)

METRICS: dict[str, Explainer] = {
    "brier": Explainer(
        title="Brier score",
        plain="The average squared miss on a probability. Lower is better; "
              "a coin toss scores about 0.25.",
        detail="$B = \\frac1n\\sum (p_i - y_i)^2$ with a draw as "
               "$y = \\tfrac12$. Strictly proper, so it cannot be gamed by "
               "misreporting a belief.",
    ),
    "skill": Explainer(
        title="Skill",
        plain="How much of the error a model removes compared with knowing "
              "nothing at all. Zero means it added nothing.",
        detail="$1 - B / B_{\\text{ref}}$, the reference being the base "
               "rate over the same matches.",
    ),
    "accuracy": Explainer(
        title="Called the winner",
        plain="How often the model's favourite won. The weakest number "
              "here, because it ignores confidence entirely.",
        detail="Share of decided matches where $p \\ge 0.5$ agreed with the "
               "result. Draws are excluded rather than counted either way.",
    ),
    "reliability": Explainer(
        title="Reliability",
        plain="Whether the probabilities can be taken at face value — did "
              "70% chances happen about 70% of the time? Lower is better.",
        detail="The weighted mean squared gap between predicted probability "
               "and observed frequency within each bin. Overconfidence "
               "lands here and nowhere else.",
    ),
    "resolution": Explainer(
        title="Resolution",
        plain="Whether the model says anything decisive, rather than "
              "hedging near the average every week. Higher is better.",
        detail="The weighted mean squared gap between each bin's observed "
               "frequency and the overall base rate. Invariant to monotone "
               "recalibration.",
    ),
}


# ---------------------------------------------------------------------------
# Page-level introductions
# ---------------------------------------------------------------------------

PAGES: dict[str, Explainer] = {
    "seasons": Explainer(
        title="How a season is reconstructed",
        plain=(
            "Any season from 1908 onward: the ladder as it stood after any "
            "round, how the season unfolded, every result, and the matches "
            "worth pointing at."
        ),
        detail=(
            "Ladders are recomputed from results rather than read from the "
            "source, because competition points have not always been 2-1-0 "
            "and finals systems have changed repeatedly. They are shown on "
            "the modern scale throughout for comparability, so a historical "
            "ladder here may not match the one published at the time.\n\n"
            "Premiership markers come from a derived honour roll rather "
            "than from grand final results, which are not the same thing: "
            "Melbourne won the 2007 and 2009 grand finals and hold neither "
            "title. Seven further seasons between 1930 and 1952 were "
            "decided by a Right of Challenge match played *after* the "
            "final, which the derivation has to outrank the final itself."
        ),
    ),
    "scorigami": Explainer(
        title="How the grid is built",
        plain=(
            "A scorigami is a scoreline that has never happened before. The "
            "grid is every scoreline in the game's history at once: how "
            "often each has occurred, and which have never occurred at all."
        ),
        detail=(
            "Orientation is winner-loser rather than home-away. A home-away "
            "grid would split 24–12 from 12–24, halving every count and "
            "doubling the apparent number of distinct scorelines.\n\n"
            "Colour is log-scaled because counts span one to several "
            "hundred. Never-played scorelines are a separate hue rather "
            "than the palest step of the ramp, since *never* and *once* are "
            "different facts.\n\n"
            "The striping after 1983 is a scoring-rule artefact: a try went "
            "from three points to four, so most scores are now sums of "
            "fours and twos and land even. An odd score needs a field goal, "
            "worth one point since 1971 and two again from 2021 beyond "
            "forty metres."
        ),
    ),
    "models": Explainer(
        title="How the models are tested",
        plain=(
            "Three different ways of predicting a rugby league match, and "
            "an honest account of how well each does. Every prediction was "
            "made before its match was played."
        ),
        detail=(
            "Leakage discipline is the thing that makes any of these "
            "numbers meaningful. Every rolling estimate — ratings, league "
            "scoring rate, margin spread, home advantage — is strictly "
            "backward-looking, and each has a test that corrupts future "
            "rows and asserts the estimate does not move.\n\n"
            "A reasonable objection to modelling 118 years as one series is "
            "that the game has changed beyond recognition. That was "
            "measured rather than assumed: skill tracks competitive balance "
            "across eras, and the apparent drop after the 2020 six-again "
            "rule is explained by the competition becoming more even, not "
            "by the model breaking."
        ),
    ),
}


ALL: tuple[Explainer, ...] = (
    (PROJECT, SCORING) + tuple(MODELS.values())
    + tuple(METRICS.values()) + tuple(PAGES.values())
)


def render(item: Explainer, expanded: bool = False) -> None:
    """Plain layer always; the specification behind a disclosure.

    Streamlit is imported here rather than at module scope so the copy can
    be tested without it, which is the point of keeping it as data.
    """
    import streamlit as st

    st.markdown(item.plain)
    with st.expander(f"{item.title} — the detail", expanded=expanded):
        st.markdown(item.detail)
        if item.caveats:
            st.markdown("**Known limitations**")
            for caveat in item.caveats:
                st.markdown(f"- {caveat}")
