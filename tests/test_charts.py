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


# --- scorigami ------------------------------------------------------------


def scorigami_frame():
    return pd.DataFrame({
        "winner_score": [0, 12, 24, 24],
        "loser_score": [0, 6, 12, 0],
        "is_draw": [True, False, False, False],
        "occurrences": [1, 40, 300, 2],
        "first_date": pd.to_datetime(["2022-05-10", "1950-04-01",
                                      "1908-05-02", "1999-03-12"]),
        "first_winner": ["Cronulla", "Souths", "Norths", "Penrith"],
        "first_loser": ["Canberra", "Balmain", "Glebe", "Manly"],
    })


def test_the_grid_is_one_heatmap():
    fig = charts.scorigami_grid(scorigami_frame())
    assert len(fig.data) == 1
    assert fig.data[0].type == "heatmap"


def test_colour_is_log_scaled():
    """Counts run 1 to several hundred; linear puts nearly every cell in
    the palest step."""
    import numpy as np
    fig = charts.scorigami_grid(scorigami_frame())
    z = np.array(fig.data[0].z, dtype=float)
    assert np.nanmax(z) == pytest.approx(np.log10(300))


def test_a_scoreline_never_played_is_left_blank():
    """Not coloured at the lightest step -- never and once are different
    facts and should not look like neighbours."""
    import numpy as np
    fig = charts.scorigami_grid(scorigami_frame())
    z = np.array(fig.data[0].z, dtype=float)
    assert np.isnan(z[5][5])
    assert fig.data[0].hoverongaps is False


def test_the_grid_uses_the_sequential_ramp_not_the_categorical_set():
    fig = charts.scorigami_grid(scorigami_frame())
    used = {c for _, c in fig.data[0].colorscale}
    assert used == set(charts.SEQUENTIAL_LIGHT)
    assert not used & set(charts.SERIES_LIGHT)


def test_the_colourbar_is_labelled_in_matches_not_logs():
    fig = charts.scorigami_grid(scorigami_frame())
    assert list(fig.data[0].colorbar.ticktext) == ["1", "10", "100"]


def test_the_grid_is_square():
    """A point on one axis has to be the same size as a point on the
    other, or the diagonal is not a diagonal."""
    fig = charts.scorigami_grid(scorigami_frame())
    assert fig.layout.yaxis.scaleanchor == "x"
    assert fig.layout.yaxis.scaleratio == 1


def test_hover_names_the_first_occurrence():
    fig = charts.scorigami_grid(scorigami_frame())
    flat = [cell for row in fig.data[0].customdata for cell in row if cell]
    assert any("Norths" in cell and "1908" in cell for cell in flat)
    assert any("once" in cell for cell in flat)


def test_an_empty_grid_is_refused():
    with pytest.raises(ValueError, match="no scorelines"):
        charts.scorigami_grid(pd.DataFrame())


def test_dark_mode_uses_its_own_ramp():
    fig = charts.scorigami_grid(scorigami_frame(), dark=True)
    assert {c for _, c in fig.data[0].colorscale} == set(charts.SEQUENTIAL_DARK)


def test_squareness_does_not_widen_the_range():
    """scaleanchor keeps cells square by padding the range unless the axes
    are told to shrink the drawing area instead -- the axis ran from -32 to
    +72 around data that stops at 24."""
    fig = charts.scorigami_grid(scorigami_frame())
    assert fig.layout.xaxis.constrain == "domain"
    assert fig.layout.yaxis.constrain == "domain"
    assert fig.layout.xaxis.range[0] >= -1
    assert fig.layout.xaxis.range[1] <= 25      # winner scores stop at 24


def test_the_winner_axis_is_the_horizontal_one():
    """Winning scores reach the high eighties and losing scores stop near
    forty, so winner-vertical makes a narrow column with dead space either
    side of it."""
    fig = charts.scorigami_grid(scorigami_frame())
    assert fig.layout.xaxis.title.text == "Winner's score"
    assert fig.layout.yaxis.title.text == "Loser's score"
    assert max(fig.data[0].x) >= max(fig.data[0].y)


def test_the_grid_is_wider_than_it_is_tall():
    fig = charts.scorigami_grid(scorigami_frame())
    span_x = fig.layout.xaxis.range[1] - fig.layout.xaxis.range[0]
    assert span_x > len(fig.data[0].y)


def test_the_loser_axis_runs_downward():
    """So the diagonal falls top-left to bottom-right, as a scorigami grid
    is conventionally read."""
    fig = charts.scorigami_grid(scorigami_frame())
    assert fig.layout.yaxis.autorange == "reversed"


def test_gaps_are_drawn_under_the_counts_in_their_own_hue():
    """Never and once are different facts; the palest step of the count
    ramp would read as once."""
    gaps = pd.DataFrame({"winner_score": [7], "loser_score": [3]})
    fig = charts.scorigami_grid(scorigami_frame(), gaps=gaps)
    assert len(fig.data) == 2
    gap_colours = {c for _, c in fig.data[0].colorscale}
    assert gap_colours == {charts.NEVER_LIGHT}
    assert not gap_colours & set(charts.SEQUENTIAL_LIGHT)
    assert fig.data[0].showscale is False


def test_the_gap_layer_says_never_played():
    gaps = pd.DataFrame({"winner_score": [7], "loser_score": [3]})
    fig = charts.scorigami_grid(scorigami_frame(), gaps=gaps)
    assert "never played" in fig.data[0].hovertemplate


def test_gaps_outside_the_capped_range_are_dropped():
    gaps = pd.DataFrame({"winner_score": [7, 50], "loser_score": [3, 20]})
    fig = charts.scorigami_grid(scorigami_frame(), gaps=gaps, max_score=12)
    import numpy as np
    assert np.nansum(np.array(fig.data[0].z, dtype=float)) == 1


def test_capping_the_range_drops_the_high_corner():
    fig = charts.scorigami_grid(scorigami_frame(), max_score=12)
    assert fig.layout.xaxis.range[1] <= 13


def test_capping_below_every_scoreline_is_refused():
    with pytest.raises(ValueError, match="within that range"):
        charts.scorigami_grid(scorigami_frame(), max_score=-1)


def test_a_wide_grid_is_tall_enough_to_fill_the_width():
    """Square cells mean height decides width. A flat cap left a 62x40
    band floating in the middle of the page with dead space either side."""
    wide = pd.DataFrame({
        "winner_score": [60, 10], "loser_score": [40, 5],
        "is_draw": [False, False], "occurrences": [1, 3],
        "first_date": pd.to_datetime(["2000-01-01", "1990-01-01"]),
        "first_winner": ["A", "B"], "first_loser": ["C", "D"]})
    fig = charts.scorigami_grid(wide)
    aspect = (fig.layout.xaxis.range[1] - fig.layout.xaxis.range[0]) / 41
    assert fig.layout.height * aspect > 1000     # implied width
