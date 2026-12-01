"""Table decoration: who won, and who won what.

Kept out of the pages and away from Streamlit so it can be tested, because
the rules here are not presentation trivia -- "which cell is the winner"
and "did this club actually hold the premiership" are both things the rest
of the project takes care to get right, and a table that quietly disagrees
with the honour roll is worse than an undecorated one.

**Nothing is carried by colour alone.** A tint is always paired with a
second channel: the winning score is also bold, and an honour is also a
glyph in a column of its own. That is not decoration either -- a shaded
cell is invisible to a screen reader and to anyone printing in greyscale,
and the glyph survives both.

The glyphs are deliberately different shapes rather than three shades of
the same one, so they separate without colour:

    PREMIER   star      won the premiership
    MINOR     diamond   finished first on the regular-season ladder
    FINALIST  dot       played in the finals
    STRIPPED  dash      won the grand final and does not hold the title
"""

from __future__ import annotations

import pandas as pd

# Streamlit applies column_config formatting to a plain frame, but a Styler
# carries its own and the config is ignored -- which is why every date came
# out as "2026-03-08 00:00:00". Dates are therefore formatted here, at the
# point the Styler is built, rather than left to the page.
DATE_FORMAT = "%Y-%m-%d"

# How the model's call is shown. A tick and a cross rather than colour,
# because correctness sits in the same table as the winner shading and two
# colour scales in one grid is one too many.
CORRECT = "\u2713"
WRONG = "\u2717"
PREDICTION_LEGEND = (f"{CORRECT} the model favoured the winner  ·  "
                     f"{WRONG} it did not  ·  a draw counts as neither")

PREMIER = "★"        # star
MINOR = "◆"          # diamond
FINALIST = "●"       # dot
STRIPPED = "—"       # em dash

LEGEND = (f"{PREMIER} premier  ·  {MINOR} minor premier  ·  "
          f"{FINALIST} finals  ·  {STRIPPED} title stripped")

# Tints, not hues: a background a cell's text still reads against. Dark mode
# needs more alpha to register on a dark surface, which is why these are two
# sets rather than one with an inverted background.
TINT_LIGHT = {"strong": "rgba(0, 184, 148, 0.18)",
              "soft": "rgba(0, 184, 148, 0.08)",
              "win": "rgba(37, 125, 224, 0.13)",
              "flag": "rgba(236, 70, 71, 0.10)"}
TINT_DARK = {"strong": "rgba(0, 168, 136, 0.30)",
             "soft": "rgba(0, 168, 136, 0.14)",
             "win": "rgba(51, 140, 237, 0.24)",
             "flag": "rgba(235, 98, 99, 0.20)"}


def tints(dark: bool = False) -> dict[str, str]:
    return TINT_DARK if dark else TINT_LIGHT


# ---------------------------------------------------------------------------
# The ladder
# ---------------------------------------------------------------------------


def honour_markers(ladder: pd.DataFrame, honours: dict) -> pd.Series:
    """One glyph per club: the premiership outranks the minor premiership.

    A club whose title was stripped gets the stripped glyph and NOT the
    premier's star. It won the grand final; it does not hold the title, and
    the table is the last place that distinction should quietly collapse.
    """
    premier = honours.get("premier")
    derived = honours.get("derived_premier")
    minor = honours.get("minor_premier")
    finalists = honours.get("finalists") or set()
    stripped = honours.get("status") == "stripped"

    def marker(club_id: str) -> str:
        if premier and club_id == premier:
            return PREMIER
        if stripped and derived and club_id == derived:
            return STRIPPED
        if minor and club_id == minor:
            return MINOR
        if club_id in finalists:
            return FINALIST
        return ""

    return ladder["club_id"].map(marker)


def _date_formats(df: pd.DataFrame) -> dict:
    """Styler format spec for dates and probabilities.

    Both are here for the same reason: Streamlit's column_config is ignored
    when a Styler is passed, so anything that needs formatting has to be
    formatted on the Styler itself.
    """
    spec = {c: (lambda v: "" if pd.isna(v) else v.strftime(DATE_FORMAT))
            for c in df.columns
            if pd.api.types.is_datetime64_any_dtype(df[c])}
    for column in ("home_win_probability", "model_confidence"):
        if column in df.columns:
            spec[column] = lambda v: "" if pd.isna(v) else f"{v:.0%}"
    return spec


def prediction_markers(results: pd.DataFrame) -> pd.Series:
    """Tick, cross, or nothing at all.

    Nothing covers two different cases that both deserve it: a draw, which
    the models are scored on as half a win so neither call is right, and a
    match with no prediction because the model had not started by then.
    """
    if "model_correct" not in results.columns:
        return pd.Series("", index=results.index, dtype="object")
    return results["model_correct"].map(
        {True: CORRECT, False: WRONG}).fillna("")


def style_ladder(ladder: pd.DataFrame, honours: dict, dark: bool = False,
                 columns: list[str] | None = None):
    """The ladder with the premier and minor premier shaded.

    Shading is on the club's name rather than the whole row: a tint across
    every numeric column makes the numbers harder to read, which is the
    opposite of what a ladder is for.
    """
    t = tints(dark)
    markers = honour_markers(ladder, honours)
    shown = ladder.copy()
    shown.insert(0, "honour", markers)
    if columns:
        shown = shown[["honour"] + columns]

    styles = pd.DataFrame("", index=shown.index, columns=shown.columns)
    name_col = "club_name" if "club_name" in shown.columns else "honour"
    for i, glyph in markers.items():
        if glyph == PREMIER:
            styles.loc[i, name_col] = f"background-color: {t['strong']}; font-weight: 600"
        elif glyph == MINOR:
            styles.loc[i, name_col] = f"background-color: {t['soft']}"
        elif glyph == STRIPPED:
            styles.loc[i, name_col] = f"background-color: {t['flag']}"
    return (shown.style.apply(lambda _: styles, axis=None)
                 .format(_date_formats(shown)))


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def winner_side(results: pd.DataFrame) -> pd.Series:
    """'home', 'away' or 'draw' for each match, from the scores.

    Derived from the scores rather than read from a winner column, because
    this table is also used for seasons where scores are missing -- eight
    played matches have none -- and those must come out as neither side
    having won instead of defaulting to a draw or to the home team.
    """
    home = pd.to_numeric(results["home_score"], errors="coerce")
    away = pd.to_numeric(results["away_score"], errors="coerce")
    out = pd.Series("", index=results.index, dtype="object")
    out[home > away] = "home"
    out[away > home] = "away"
    out[home.eq(away) & home.notna()] = "draw"
    return out


def style_results(results: pd.DataFrame, dark: bool = False,
                  columns: list[str] | None = None):
    """Results with the winning side's name and score picked out.

    Both cells of the winning side are tinted and bolded -- the name as well
    as the score, so the eye can run down either column. A draw tints
    neither side; a match with no score recorded tints nothing at all.
    """
    t = tints(dark)
    side = winner_side(results)
    shown = results[columns] if columns else results.copy()
    styles = pd.DataFrame("", index=shown.index, columns=shown.columns)
    win = f"background-color: {t['win']}; font-weight: 600"

    if "model_correct" in results.columns and "model_call" in styles.columns:
        shown = shown.copy()
        shown["model_call"] = prediction_markers(results)

    pairs = {"home": ("home", "home_score"), "away": ("away", "away_score")}
    for i, winner in side.items():
        for col in pairs.get(winner, ()):
            if col in styles.columns:
                styles.loc[i, col] = win
    return (shown.style.apply(lambda _: styles, axis=None)
                 .format(_date_formats(shown)))
