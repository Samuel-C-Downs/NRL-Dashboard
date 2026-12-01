"""Table decoration tests.

The two rules worth guarding: a stripped title never shows as a premiership,
and a match with no score recorded shows no winner.
"""

import pandas as pd
import pytest

import tables


def ladder(*club_ids):
    return pd.DataFrame({
        "club_id": list(club_ids),
        "club_name": [c.title() for c in club_ids],
        "competition_points": range(len(club_ids) * 2, 0, -2),
    })


def honours(premier=None, derived=None, minor=None, finalists=(),
            status="awarded"):
    return {"premier": premier, "derived_premier": derived,
            "minor_premier": minor, "finalists": set(finalists),
            "status": status, "note": ""}


# --- honour markers -------------------------------------------------------


def test_premier_gets_the_star():
    marks = tables.honour_markers(
        ladder("penrith", "melbourne"),
        honours(premier="penrith", derived="penrith"))
    assert marks.tolist() == [tables.PREMIER, ""]


def test_minor_premier_gets_the_diamond():
    marks = tables.honour_markers(
        ladder("penrith", "melbourne"),
        honours(premier="melbourne", minor="penrith"))
    assert marks.tolist() == [tables.MINOR, tables.PREMIER]


def test_premiership_outranks_the_minor_premiership():
    """A club that won both gets the star, not two glyphs."""
    marks = tables.honour_markers(
        ladder("penrith"), honours(premier="penrith", minor="penrith"))
    assert marks.tolist() == [tables.PREMIER]


def test_finalists_get_the_dot():
    marks = tables.honour_markers(
        ladder("penrith", "melbourne", "brisbane"),
        honours(premier="penrith", finalists=("penrith", "melbourne")))
    assert marks.tolist() == [tables.PREMIER, tables.FINALIST, ""]


def test_a_stripped_title_is_not_shown_as_a_premiership():
    """Melbourne 2007: won the grand final, holds no title. The star here
    would contradict the honour roll the rest of the project maintains."""
    marks = tables.honour_markers(
        ladder("melbourne", "manly-warringah"),
        honours(premier=None, derived="melbourne",
                minor="manly-warringah", status="stripped"))
    assert marks.tolist() == [tables.STRIPPED, tables.MINOR]


def test_no_club_is_marked_premier_in_a_stripped_season():
    marks = tables.honour_markers(
        ladder("melbourne", "manly-warringah"),
        honours(premier=None, derived="melbourne", status="stripped"))
    assert tables.PREMIER not in set(marks)


def test_a_season_with_no_honours_marks_nothing():
    marks = tables.honour_markers(ladder("penrith", "melbourne"), honours())
    assert set(marks) == {""}


# --- ladder styling -------------------------------------------------------


def test_styled_ladder_adds_the_honour_column_first():
    styled = tables.style_ladder(
        ladder("penrith", "melbourne"), honours(premier="penrith"))
    assert list(styled.data.columns)[0] == "honour"


def test_styled_ladder_keeps_every_club():
    frame = ladder("penrith", "melbourne", "brisbane")
    styled = tables.style_ladder(frame, honours(premier="penrith"))
    assert len(styled.data) == 3


def test_premier_shading_pairs_a_tint_with_boldface():
    """Never colour alone."""
    styled = tables.style_ladder(
        ladder("penrith"), honours(premier="penrith"))
    rendered = styled.to_html()
    assert "font-weight: 600" in rendered
    assert "background-color" in rendered


def test_dark_mode_uses_its_own_tints():
    assert tables.tints(dark=True) != tables.tints(dark=False)


# --- the winner ------------------------------------------------------------


def results(rows):
    return pd.DataFrame(rows, columns=["home", "home_score",
                                       "away", "away_score"])


def test_home_win_is_detected():
    side = tables.winner_side(results([("Penrith", 20, "Melbourne", 14)]))
    assert side.tolist() == ["home"]


def test_away_win_is_detected():
    side = tables.winner_side(results([("Penrith", 6, "Melbourne", 30)]))
    assert side.tolist() == ["away"]


def test_a_draw_has_no_winner():
    side = tables.winner_side(results([("Penrith", 12, "Melbourne", 12)]))
    assert side.tolist() == ["draw"]


def test_a_match_with_no_score_has_no_winner():
    """Eight played matches in the source have no score. Defaulting those to
    a draw, or to the home side, would invent a result."""
    side = tables.winner_side(results([("Souths", None, "Balmain", None)]))
    assert side.tolist() == [""]


def test_a_half_recorded_score_has_no_winner():
    side = tables.winner_side(results([("Souths", 14, "Balmain", None)]))
    assert side.tolist() == [""]


def styled_cells(styler) -> set[str]:
    """Which cells carry a style, by column name.

    Read off the Styler's computed context rather than its HTML: identical
    rules are collapsed into one selector covering several cells, so
    counting occurrences in the markup says nothing about how many cells
    were styled.
    """
    styler._compute()
    columns = list(styler.data.columns)
    return {columns[col] for (_, col), styles in styler.ctx.items() if styles}


def test_winner_cells_are_tinted_and_bolded():
    """Both of the winner's cells, so the eye can run down either column."""
    styled = tables.style_results(results([("Penrith", 20, "Melbourne", 14)]))
    assert styled_cells(styled) == {"home", "home_score"}
    assert "font-weight: 600" in styled.to_html()


def test_an_away_win_styles_the_away_cells():
    styled = tables.style_results(results([("Penrith", 6, "Melbourne", 30)]))
    assert styled_cells(styled) == {"away", "away_score"}


def test_a_scoreless_match_tints_nothing():
    styled = tables.style_results(results([("Souths", None, "Balmain", None)]))
    assert "background-color" not in styled.to_html()


def test_a_draw_tints_nothing():
    styled = tables.style_results(results([("Penrith", 12, "Melbourne", 12)]))
    assert "background-color" not in styled.to_html()


def test_styling_survives_a_column_subset():
    frame = results([("Penrith", 20, "Melbourne", 14)])
    frame["venue_name"] = "BlueBet"
    styled = tables.style_results(frame, columns=["home", "home_score",
                                                  "away", "away_score"])
    assert "venue_name" not in styled.data.columns
    assert "background-color" in styled.to_html()


def test_dates_lose_their_midnight_timestamp():
    """column_config formatting is ignored when a Styler is passed, so the
    Styler has to format dates itself -- every date read "00:00:00"."""
    frame = results([("Penrith", 20, "Melbourne", 14)])
    frame["match_date"] = pd.to_datetime(["2026-03-08"])
    html = tables.style_results(frame).to_html()
    assert "2026-03-08" in html
    assert "00:00:00" not in html


def test_a_missing_date_renders_blank_not_nat():
    frame = results([("Penrith", 20, "Melbourne", 14)])
    frame["match_date"] = pd.to_datetime([None])
    assert "NaT" not in tables.style_results(frame).to_html()


def test_the_ladder_formats_dates_too():
    frame = ladder("penrith")
    frame["last_played"] = pd.to_datetime(["2026-09-20"])
    html = tables.style_ladder(frame, honours(premier="penrith")).to_html()
    assert "00:00:00" not in html


# --- the model's call ------------------------------------------------------


def predictions(correct):
    frame = results([("Penrith", 20, "Melbourne", 14)] * len(correct))
    frame["model_correct"] = correct
    frame["model_call"] = ""
    frame["home_win_probability"] = 0.62
    return frame


def test_a_right_call_gets_a_tick():
    assert tables.prediction_markers(predictions([True])).tolist() == [
        tables.CORRECT]


def test_a_wrong_call_gets_a_cross():
    assert tables.prediction_markers(predictions([False])).tolist() == [
        tables.WRONG]


def test_an_undecided_call_gets_nothing():
    """A draw, or a match the model had no rating for."""
    assert tables.prediction_markers(predictions([None])).tolist() == [""]


def test_a_frame_with_no_model_marks_nothing():
    assert set(tables.prediction_markers(
        results([("Penrith", 20, "Melbourne", 14)]))) == {""}


def test_probabilities_render_as_percentages():
    styled = tables.style_results(predictions([True]))
    assert "62%" in styled.to_html()


def test_the_call_column_is_filled_in_by_the_styler():
    styled = tables.style_results(predictions([True, False]),
                                  columns=["home", "model_call"])
    assert styled.data["model_call"].tolist() == [tables.CORRECT,
                                                  tables.WRONG]


def test_the_models_call_does_not_shade_anything():
    """Winner shading owns the colour in this table; correctness is a glyph,
    so two colour scales never compete in one grid."""
    right = tables.style_results(predictions([True]),
                                 columns=["home", "home_score", "away",
                                          "away_score", "model_call"])
    assert styled_cells(right) == {"home", "home_score"}
