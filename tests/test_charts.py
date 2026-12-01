"""Chart builder tests.

No Streamlit involved -- these build plotly figures and inspect them, so the
palette rules and the no-dual-axis rule are enforced by the suite rather
than by remembering to follow them.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import charts  # noqa: E402


def timeline(n_clubs: int = 3) -> pd.DataFrame:
    rows = []
    for i in range(n_clubs):
        for season in range(2000, 2011):
            rows.append({"season": season, "club_name": f"Club {i}",
                         "club_id": f"c{i}", "rating": 1500 + i * 20 + season % 7})
    return pd.DataFrame(rows)


LADDER = pd.DataFrame({
    "short_name": ["Penrith", "Melbourne", "Souths"],
    "competition_points": [34, 30, 26],
})


# --- palette rules --------------------------------------------------------


def test_palette_has_eight_validated_slots():
    assert len(charts.palette(dark=False)) == 8
    assert len(charts.palette(dark=True)) == 8


def test_dark_palette_is_a_different_set():
    """Dark steps are selected for the dark surface, not an inversion of
    the light ones."""
    assert charts.palette(dark=True) != charts.palette(dark=False)


def test_hues_are_assigned_in_fixed_order():
    """Series 1 is always slot 1, whatever else is on the chart -- colour
    follows the entity, never its rank."""
    one = charts.rating_timeline(timeline(1))
    three = charts.rating_timeline(timeline(3))
    assert one.data[0].line.color == three.data[0].line.color


def test_too_many_series_is_refused_not_cycled():
    """A ninth series must not get a generated colour."""
    with pytest.raises(ValueError, match="exceeds"):
        charts.rating_timeline(timeline(9))


def test_scatter_caps_lower_than_lines():
    """Only three slots clear the floors when every pair is on screen."""
    assert charts.MAX_SERIES_SCATTER < charts.MAX_SERIES
    assert charts.MAX_SERIES_SCATTER == 3


def test_calibration_refuses_a_fourth_model():
    df = pd.DataFrame({
        "model": sum([[m] * 3 for m in ("a", "b", "c", "d")], []),
        "predicted": [0.2, 0.5, 0.8] * 4,
        "actual": [0.25, 0.5, 0.75] * 4,
        "matches": [100, 200, 150] * 4,
    })
    with pytest.raises(ValueError, match="exceeds"):
        charts.calibration_chart(df)


# --- legends and labels ---------------------------------------------------


def test_single_series_has_no_legend():
    """The title names it; a legend box would be chart junk."""
    assert charts.rating_timeline(timeline(1)).layout.showlegend is False


def test_two_or_more_series_have_a_legend():
    assert charts.rating_timeline(timeline(2)).layout.showlegend is True
    assert charts.rating_timeline(timeline(6)).layout.showlegend is True


def test_few_series_are_also_labelled_directly():
    """Up to four, identity does not rest on colour alone."""
    assert len(charts.rating_timeline(timeline(3)).layout.annotations) == 3


def test_many_series_rely_on_the_legend():
    assert len(charts.rating_timeline(timeline(6)).layout.annotations) == 0


def test_ladder_labels_every_bar():
    """One series, so no legend -- and the values are the relief the
    palette's contrast warning requires."""
    fig = charts.ladder_bar(LADDER)
    assert fig.layout.showlegend is False
    assert list(fig.data[0].text) == [26, 30, 34]


# --- no dual axes ---------------------------------------------------------


def test_no_chart_declares_a_second_y_axis():
    """Two measures on different scales get two charts. A second y-axis
    would invent a relationship out of the scaling."""
    figures = [
        charts.rating_timeline(timeline(3)),
        charts.ladder_bar(LADDER),
        charts.home_advantage_chart(pd.DataFrame({
            "season": [2000, 2001], "implied": [50, 55], "used": [48, 52]})),
        charts.balance_vs_skill(pd.DataFrame({
            "season": [2000, 2001], "noll_scully": [1.5, 1.7],
            "skill": [0.1, 0.15]})),
    ]
    for fig in figures:
        assert "yaxis2" not in fig.layout
        for trace in fig.data:
            assert getattr(trace, "yaxis", None) in (None, "y")


def test_home_advantage_plots_only_the_rating_series():
    """The win rate it derives from is on a 0-1 scale and belongs
    elsewhere, not on a second axis."""
    df = pd.DataFrame({"season": [2000, 2001], "implied": [50, 55],
                       "used": [48, 52], "home_win_rate": [0.57, 0.58]})
    fig = charts.home_advantage_chart(df)
    assert len(fig.data) == 2
    names = {t.name for t in fig.data}
    assert not any("rate" in n.lower() for n in names)


# --- hover and marks ------------------------------------------------------


def test_line_charts_use_a_unified_crosshair():
    assert charts.rating_timeline(timeline(3)).layout.hovermode == "x unified"


def test_every_trace_has_a_hover_template():
    fig = charts.rating_timeline(timeline(2))
    assert all(t.hovertemplate for t in fig.data)


def test_lines_are_two_pixels():
    for trace in charts.rating_timeline(timeline(3)).data:
        assert trace.line.width == 2


def test_scatter_markers_clear_the_minimum():
    df = pd.DataFrame({
        "model": ["elo"] * 3,
        "predicted": [0.2, 0.5, 0.8], "actual": [0.25, 0.5, 0.75],
        "matches": [30, 2000, 500],
    })
    sizes = charts.calibration_chart(df).data[1].marker.size
    assert min(sizes) >= 8


def test_bars_carry_a_surface_gap():
    """A 2px surface-coloured edge keeps adjacent fills from touching."""
    fig = charts.ladder_bar(LADDER)
    assert fig.data[0].marker.line.width == 2


# --- theming --------------------------------------------------------------


@pytest.mark.parametrize("dark", [False, True])
def test_surface_matches_the_mode(dark):
    fig = charts.rating_timeline(timeline(2), dark=dark)
    expected = charts.SURFACE_DARK if dark else charts.SURFACE_LIGHT
    assert fig.layout.paper_bgcolor == expected
    assert fig.layout.plot_bgcolor == expected


def test_calibration_includes_the_reference_diagonal():
    df = pd.DataFrame({"model": ["elo"] * 2, "predicted": [0.2, 0.8],
                       "actual": [0.25, 0.75], "matches": [100, 100]})
    fig = charts.calibration_chart(df)
    assert fig.data[0].name == "Perfect calibration"
    assert list(fig.data[0].x) == [0, 1]


# --- the progression chart ------------------------------------------------


def progression_frame(clubs=("penrith", "melbourne", "brisbane"), rounds=6):
    rows = []
    for i, club in enumerate(clubs):
        for rnd in range(1, rounds + 1):
            rows.append({"club_id": club, "short_name": club.title(),
                         "round_number": rnd,
                         "competition_points": 2 * rnd - i,
                         "ladder_position": i + 1})
    return pd.DataFrame(rows)


def test_progression_draws_every_club():
    fig = charts.progression_chart(progression_frame())
    assert len(fig.data) == 3


def test_unhighlighted_clubs_are_muted_and_unlegended():
    """Context, not competition for attention."""
    fig = charts.progression_chart(progression_frame(), highlight=("penrith",))
    muted = [tr for tr in fig.data if tr.showlegend is False]
    assert len(muted) == 2
    assert all(tr.line.width == 1 for tr in muted)
    assert all(tr.opacity and tr.opacity < 0.5 for tr in muted)


def test_a_muted_club_keeps_its_hover():
    """Nothing is hidden -- an unselected club can still be read off."""
    fig = charts.progression_chart(progression_frame(), highlight=("penrith",))
    muted = [tr for tr in fig.data if tr.showlegend is False]
    assert all(tr.hovertemplate for tr in muted)


def test_highlighted_clubs_take_the_palette_in_order():
    fig = charts.progression_chart(progression_frame(),
                                   highlight=("melbourne", "penrith"))
    picked = [tr for tr in fig.data if tr.showlegend is not False]
    assert [tr.line.color for tr in picked] == list(charts.SERIES_LIGHT[:2])


def test_highlighted_clubs_are_directly_labelled():
    """So identity never rests on colour alone."""
    fig = charts.progression_chart(progression_frame(),
                                   highlight=("melbourne", "penrith"))
    labelled = {a.text for a in fig.layout.annotations}
    assert labelled == {"Melbourne", "Penrith"}


def test_more_than_four_highlights_is_refused():
    frame = progression_frame(("a", "b", "c", "d", "e", "f"))
    with pytest.raises(ValueError, match="exceeds"):
        charts.progression_chart(frame,
                                 highlight=("a", "b", "c", "d", "e"))


def test_duplicate_highlights_collapse():
    fig = charts.progression_chart(progression_frame(),
                                   highlight=("penrith", "penrith"))
    picked = [tr for tr in fig.data if tr.showlegend is not False]
    assert len(picked) == 1


def test_a_bump_chart_puts_first_place_at_the_top():
    fig = charts.progression_chart(progression_frame(),
                                   value="ladder_position",
                                   y_title="Ladder position")
    assert fig.layout.yaxis.autorange == "reversed"


def test_points_chart_is_not_reversed():
    fig = charts.progression_chart(progression_frame())
    assert fig.layout.yaxis.autorange != "reversed"


def test_axis_titles_get_room_beneath_them():
    """A bottom margin of 16px puts the x-axis title on top of its own tick
    labels; this was visible on the ladder chart before it was caught."""
    fig = charts.ladder_bar(pd.DataFrame({
        "short_name": ["Penrith", "Melbourne"],
        "competition_points": [40, 32]}))
    assert fig.layout.margin.b >= 40


def test_category_labels_are_not_clipped():
    """Long club names on a horizontal bar need automargin, or Plotly cuts
    them to the fixed left margin -- "Canterbury-Bankstown" became "ns"."""
    fig = charts.ladder_bar(pd.DataFrame({
        "short_name": ["Canterbury-Bankstown Bulldogs", "Melbourne"],
        "competition_points": [40, 32]}))
    assert fig.layout.yaxis.automargin
