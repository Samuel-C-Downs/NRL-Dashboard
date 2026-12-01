"""Chart builders for the dashboard.

One module so every chart in the app shares a palette, a grid weight and a
hover convention -- the alternative is each page inventing its own and the
whole thing reading as a collection rather than a product.

**The palette is validated, not chosen by eye.** Eight categorical hues in a
fixed order, checked for colourblind separation against the chart surface in
both light and dark mode (worst adjacent CVD delta-E 11.8 light, 10.1 dark,
against a target of 8). Two rules follow from that validation and are
enforced below rather than left to the caller:

* **Hues are assigned in fixed order and never cycled.** A ninth series does
  not get a generated colour; `MAX_SERIES` caps it and the caller folds the
  remainder or facets instead.
* **Scatter forms cap at three.** Lines and bars only need adjacent pairs to
  be distinguishable; a scatter puts every pair on screen at once, and only
  the first three slots clear the floors for all pairs.

Dark mode is a separate selected set of steps for the dark surface, not an
automatic inversion of the light one.

**No dual axes anywhere.** Two measures on different scales get two charts.
The home-advantage view is the case in point: a win rate runs 0 to 1 and a
rating runs 0 to 110, so plotting them on one pair of axes would invent a
relationship from the scaling. Only the two rating series share a chart.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

# Validated categorical order. Light and dark are the same eight hues
# stepped for their own surface.
SERIES_LIGHT = ("#257de0", "#f47230", "#00b894", "#f2a600",
                "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SERIES_DARK = ("#338ced", "#e76624", "#00a888", "#d28e05",
               "#e24d8b", "#0aac23", "#9887ef", "#eb6263")

# Magnitude is one hue, light to dark -- never the categorical set, and
# never a rainbow. These are the blue ramp the categorical order's first
# slot is drawn from, stepped for each surface.
SEQUENTIAL_LIGHT = ("#eaf2fd", "#c7dcf9", "#9cc2f2", "#6ba4e9",
                    "#3d85dd", "#1f66c4", "#124a93")
SEQUENTIAL_DARK = ("#14263c", "#1a3759", "#1f4b7c", "#2462a4",
                   "#2f7cc8", "#5a9ce0", "#8fbdee")

# "Never played" is a state, not a quantity, so it gets a hue outside the
# magnitude ramp. The palest blue would read as "once".
NEVER_LIGHT, NEVER_DARK = "#f0e3cd", "#4a3a22"

SURFACE_LIGHT, SURFACE_DARK = "#ffffff", "#191919"
TEXT_LIGHT, TEXT_DARK = "#191919", "#efefef"
MUTED_LIGHT, MUTED_DARK = "#666666", "#9c9c9c"
GRID_LIGHT, GRID_DARK = "#e8e8e8", "#303030"

# Lines and bars need only adjacent hues to separate; a scatter shows every
# pair at once and only three slots clear the floors for all pairs.
MAX_SERIES = 8
MAX_SERIES_SCATTER = 3

# A legend is always present from two series up; at four or fewer the lines
# are also labelled directly, so identity never rests on colour alone.
DIRECT_LABEL_LIMIT = 4


def palette(dark: bool = False) -> tuple[str, ...]:
    return SERIES_DARK if dark else SERIES_LIGHT


def _theme(dark: bool) -> dict:
    return {
        "surface": SURFACE_DARK if dark else SURFACE_LIGHT,
        "text": TEXT_DARK if dark else TEXT_LIGHT,
        "muted": MUTED_DARK if dark else MUTED_LIGHT,
        "grid": GRID_DARK if dark else GRID_LIGHT,
        "series": palette(dark),
    }


def _base(fig: go.Figure, dark: bool, title: str | None = None,
          x_title: str | None = None, y_title: str | None = None,
          height: int = 420, show_legend: bool = True) -> go.Figure:
    """Shared layout: recessive axes, a readable hover, no chart junk."""
    t = _theme(dark)
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=t["text"])) if title else None,
        paper_bgcolor=t["surface"],
        plot_bgcolor=t["surface"],
        font=dict(color=t["text"], size=13),
        height=height,
        # Bottom margin has to clear the tick labels AND the axis title,
        # or the title lands on top of the numbers. automargin below grows
        # these further when a categorical axis has long labels -- without
        # it a horizontal bar chart clips club names to "ns" and "ra".
        margin=dict(l=16, r=16, t=48 if title else 16,
                    b=48 if x_title else 16),
        showlegend=show_legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0,
                    font=dict(color=t["muted"], size=12)),
        hoverlabel=dict(bgcolor=t["surface"], bordercolor=t["grid"],
                        font=dict(color=t["text"], size=12)),
    )
    axis = dict(gridcolor=t["grid"], zerolinecolor=t["grid"],
                linecolor=t["grid"], tickfont=dict(color=t["muted"], size=12),
                title_font=dict(color=t["muted"], size=12),
                # automargin grows the margin to fit long category labels;
                # title_standoff keeps the axis title off its own tick
                # labels. Both are needed -- with automargin alone the
                # titles were drawn straight over the numbers.
                automargin=True, title_standoff=16)
    fig.update_xaxes(title=x_title, showgrid=False, **axis)
    fig.update_yaxes(title=y_title, showgrid=True, **axis)
    return fig


def _too_many(count: int, limit: int) -> str | None:
    if count <= limit:
        return None
    return (f"{count} series exceeds the {limit} the palette validates for "
            f"this chart type -- fold the rest into a group or facet instead "
            f"of adding an unvalidated colour")


# ---------------------------------------------------------------------------
# Lines over time
# ---------------------------------------------------------------------------


def rating_timeline(df: pd.DataFrame, dark: bool = False,
                    value: str = "rating", label: str = "club_name",
                    title: str | None = None,
                    y_title: str = "Rating",
                    hover_format: str = ".0f") -> go.Figure:
    """One line per club, end-of-season rating against season.

    Expects long form: a row per club per season.
    """
    t = _theme(dark)
    names = list(dict.fromkeys(df[label]))
    problem = _too_many(len(names), MAX_SERIES)
    if problem:
        raise ValueError(problem)

    fig = go.Figure()
    for i, name in enumerate(names):
        block = df[df[label].eq(name)].sort_values("season")
        fig.add_trace(go.Scatter(
            x=block["season"], y=block[value], name=str(name),
            mode="lines", line=dict(color=t["series"][i], width=2),
            hovertemplate=f"<b>{name}</b><br>%{{x}}: "
                          f"%{{y:{hover_format}}}<extra></extra>",
        ))

    # Direct labels at the final point, so identity does not rest on colour.
    if 2 <= len(names) <= DIRECT_LABEL_LIMIT:
        for i, name in enumerate(names):
            block = df[df[label].eq(name)].sort_values("season")
            if block.empty:
                continue
            last = block.iloc[-1]
            fig.add_annotation(
                x=last["season"], y=last[value], text=str(name),
                showarrow=False, xanchor="left", xshift=8,
                font=dict(color=t["series"][i], size=12),
            )

    fig = _base(fig, dark, title, "Season", y_title,
                show_legend=len(names) >= 2)
    fig.update_layout(hovermode="x unified")
    return fig


def progression_chart(df: pd.DataFrame, dark: bool = False,
                      highlight: tuple[str, ...] = (),
                      value: str = "competition_points",
                      y_title: str = "Competition points",
                      label: str = "short_name",
                      key: str = "club_id") -> go.Figure:
    """A season round by round, with up to four clubs picked out.

    Sixteen lines in sixteen colours is not a chart, it is a colour-matching
    puzzle: the palette only validates eight hues, and even four is hard to
    track across a crossing bundle. So the whole competition is drawn in
    grey for context and the selected clubs are drawn over it in the
    validated order, labelled at their final point. Identity never rests on
    colour -- every highlighted line carries its own name.

    Nothing is hidden. A muted line keeps its hover, so a club not selected
    can still be read off the chart.
    """
    t = _theme(dark)
    highlight = tuple(dict.fromkeys(highlight))
    problem = _too_many(len(highlight), DIRECT_LABEL_LIMIT)
    if problem:
        raise ValueError(problem)

    reverse = value == "ladder_position"
    fig = go.Figure()

    # Context first, so the selected lines sit on top of it.
    for club in dict.fromkeys(df[key]):
        if club in highlight:
            continue
        block = df[df[key].eq(club)].sort_values("round_number")
        if block.empty:
            continue
        name = str(block.iloc[0][label])
        fig.add_trace(go.Scatter(
            x=block["round_number"], y=block[value], name=name,
            mode="lines", line=dict(color=t["muted"], width=1),
            opacity=0.35, showlegend=False,
            hovertemplate=f"{name}<br>round %{{x}}: %{{y:.0f}}<extra></extra>",
        ))

    for i, club in enumerate(highlight):
        block = df[df[key].eq(club)].sort_values("round_number")
        if block.empty:
            continue
        name = str(block.iloc[0][label])
        fig.add_trace(go.Scatter(
            x=block["round_number"], y=block[value], name=name,
            mode="lines", line=dict(color=t["series"][i], width=2),
            hovertemplate=f"<b>{name}</b><br>round %{{x}}: "
                          f"%{{y:.0f}}<extra></extra>",
        ))
        last = block.iloc[-1]
        fig.add_annotation(
            x=last["round_number"], y=last[value], text=name,
            showarrow=False, xanchor="left", xshift=8,
            font=dict(color=t["series"][i], size=12),
        )

    fig = _base(fig, dark, None, "Round", y_title,
                show_legend=len(highlight) >= 2)
    if reverse:
        # Position 1 belongs at the top; a bump chart read upside down is
        # worse than no bump chart.
        fig.update_yaxes(autorange="reversed", dtick=1)
    # Room on the right for the direct labels.
    fig.update_xaxes(range=[df["round_number"].min() - 0.5,
                            df["round_number"].max() + 2.5])
    return fig


def home_advantage_chart(df: pd.DataFrame, dark: bool = False) -> go.Figure:
    """Home advantage in rating points: what each season implied, and what
    the model used.

    Both series are in rating points, which is the only reason they share a
    chart. The win rate they derive from is on a 0-1 scale and belongs in
    its own chart or the table beneath -- putting it on a second y-axis
    would manufacture a relationship out of the scaling.
    """
    t = _theme(dark)
    fig = go.Figure()
    for i, (column, name) in enumerate((
        ("implied", "Implied by that season"),
        ("used", "Used by the model (lagged 10 seasons)"),
    )):
        if column not in df.columns:
            continue
        fig.add_trace(go.Scatter(
            x=df["season"], y=df[column], name=name, mode="lines",
            line=dict(color=t["series"][i], width=2),
            hovertemplate=f"<b>{name}</b><br>%{{x}}: "
                          f"%{{y:.0f}} pts<extra></extra>",
        ))
    fig = _base(fig, dark, None, "Season", "Rating points")
    fig.update_layout(hovermode="x unified")
    return fig


# ---------------------------------------------------------------------------
# Bars
# ---------------------------------------------------------------------------


def ladder_bar(df: pd.DataFrame, dark: bool = False,
               value: str = "competition_points",
               label: str = "short_name") -> go.Figure:
    """Ladder as a horizontal bar, leader at the top.

    One series, so no legend -- the axis names every bar. The value is
    labelled on each bar, which is also the relief the palette's contrast
    warning requires.
    """
    t = _theme(dark)
    block = df.sort_values(value, ascending=True)
    fig = go.Figure(go.Bar(
        x=block[value], y=block[label], orientation="h",
        marker=dict(color=t["series"][0],
                    line=dict(color=t["surface"], width=2)),
        text=block[value], textposition="outside",
        textfont=dict(color=t["muted"], size=12),
        hovertemplate="<b>%{y}</b><br>%{x} points<extra></extra>",
    ))
    fig = _base(fig, dark, None, "Competition points", None,
                height=max(320, 28 * len(block)), show_legend=False)
    fig.update_xaxes(showgrid=True)
    fig.update_yaxes(showgrid=False)
    return fig


def margin_chart(df: pd.DataFrame, dark: bool = False) -> go.Figure:
    """The modelled distribution of a match's margin.

    The score model's distinguishing output -- neither rating model produces
    anything like it.
    """
    t = _theme(dark)
    fig = go.Figure(go.Bar(
        x=df["margin"], y=df["probability"],
        marker=dict(color=t["series"][0],
                    line=dict(color=t["surface"], width=1)),
        hovertemplate="margin %{x:+d}<br>%{y:.1%}<extra></extra>",
    ))
    fig = _base(fig, dark, None, "Home margin", "Probability",
                height=320, show_legend=False)
    fig.update_yaxes(tickformat=".1%")
    return fig


# ---------------------------------------------------------------------------
# Scatter -- capped at three series
# ---------------------------------------------------------------------------


def calibration_chart(df: pd.DataFrame, dark: bool = False,
                      models: list[str] | None = None) -> go.Figure:
    """Predicted probability against what actually happened.

    The diagonal is a perfectly honest model. Points above it mean the
    outcome happened more often than predicted; below, less. Marker size
    carries how many matches sit behind each point, because a bucket of
    thirty says far less than one of three thousand.
    """
    t = _theme(dark)
    # Whatever models the frame actually holds, in the order they appear.
    # A hardcoded list would silently drop an unexpected name and draw an
    # empty chart rather than plotting it or refusing.
    models = models or list(dict.fromkeys(df["model"]))
    if not models:
        raise ValueError("no models in the frame to plot")
    problem = _too_many(len(models), MAX_SERIES_SCATTER)
    if problem:
        raise ValueError(problem)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
        line=dict(color=t["muted"], width=1, dash="dot"),
        hoverinfo="skip", showlegend=True,
    ))
    for i, model in enumerate(models):
        block = df[df["model"].eq(model)]
        sizes = block["matches"]
        fig.add_trace(go.Scatter(
            x=block["predicted"], y=block["actual"], name=model,
            mode="markers",
            marker=dict(color=t["series"][i],
                        size=(8 + 22 * (sizes / sizes.max())).clip(lower=8),
                        line=dict(color=t["surface"], width=2)),
            customdata=sizes,
            hovertemplate=f"<b>{model}</b><br>predicted %{{x:.3f}}<br>"
                          f"actual %{{y:.3f}}<br>%{{customdata:,}} matches"
                          f"<extra></extra>",
        ))
    fig = _base(fig, dark, None, "Predicted", "Actual")
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    return fig


def balance_vs_skill(df: pd.DataFrame, dark: bool = False) -> go.Figure:
    """Model skill against how even the season was.

    The project's most interesting finding, as one picture: skill tracks
    competitive balance at r = 0.87, so a season the model reads badly is
    usually an even one rather than a failure of the model. Colour carries
    the season so the eras separate without a second series.
    """
    t = _theme(dark)
    fig = go.Figure(go.Scatter(
        x=df["noll_scully"], y=df["skill"], mode="markers",
        marker=dict(
            color=df["season"], colorscale="Blues", size=11,
            line=dict(color=t["surface"], width=2),
            colorbar=dict(title=dict(text="Season",
                                     font=dict(color=t["muted"], size=12)),
                          tickfont=dict(color=t["muted"], size=11),
                          outlinewidth=0),
        ),
        customdata=df["season"],
        hovertemplate="<b>%{customdata}</b><br>balance %{x:.2f}<br>"
                      "skill %{y:.3f}<extra></extra>",
    ))
    fig = _base(fig, dark, None,
                "Competitive imbalance (Noll-Scully; 1.0 = coin toss)",
                "Model skill", show_legend=False)
    return fig


# ---------------------------------------------------------------------------
# Scorigami
# ---------------------------------------------------------------------------


def sequential(dark: bool = False) -> list:
    """The magnitude ramp as Plotly colorscale stops."""
    steps = SEQUENTIAL_DARK if dark else SEQUENTIAL_LIGHT
    last = len(steps) - 1
    return [[i / last, c] for i, c in enumerate(steps)]


def scorigami_grid(df: pd.DataFrame, dark: bool = False,
                   gaps: pd.DataFrame | None = None,
                   max_score: int | None = None,
                   height: int | None = None) -> go.Figure:
    """Every scoreline ever played: winner's score across, loser's down.

    **Winner on the horizontal axis.** Winning scores reach the high
    eighties and losing scores stop around forty, so winner-vertical makes
    a narrow column with dead space either side. Across, the same data is
    a wide band that uses the width it is given.

    **Loser's score increases downward**, so the diagonal runs top-left to
    bottom-right and the blank half sits below it -- matching how a
    scorigami grid is conventionally read.

    **Winner-loser, not home-away.** 24-12 and 12-24 are the same
    scoreline; a home-away grid splits them, halving every count and
    doubling the apparent number of distinct scores. Draws land on the
    diagonal and nothing can sit beyond it.

    **Colour is log-scaled.** Counts run from one to several hundred, so a
    linear ramp puts almost every cell in the lightest step. The colourbar
    is labelled with real counts, not logs.

    **Never-played scorelines are their own colour, not the palest blue.**
    Passing `gaps` draws them in a warm tone underneath the counts, so
    "never" and "once" are told apart by hue rather than by two
    indistinguishable steps of the same ramp.
    """
    import numpy as np

    t = _theme(dark)
    if df.empty:
        raise ValueError("no scorelines to plot")

    top = int(max_score if max_score is not None
              else df["winner_score"].max())
    block = df[(df["winner_score"] <= top) & (df["loser_score"] <= top)]
    if block.empty:
        raise ValueError("no scorelines to plot within that range")

    winners = list(range(top + 1))
    losers = list(range(int(block["loser_score"].max()) + 1))
    counts = np.full((len(losers), len(winners)), np.nan)
    hover = [["" for _ in winners] for _ in losers]

    for row in block.itertuples(index=False):
        w, l = int(row.winner_score), int(row.loser_score)
        counts[l][w] = row.occurrences
        when = pd.to_datetime(row.first_date).strftime("%d %b %Y")
        times = "once" if row.occurrences == 1 else f"{row.occurrences} times"
        hover[l][w] = (
            f"<b>{w}–{l}</b>{' (draw)' if row.is_draw else ''}<br>"
            f"{times}<br>first: {row.first_winner} v {row.first_loser}"
            f"<br>{when}")

    fig = go.Figure()

    # Gaps underneath, in a hue of their own. A flat one-value heatmap so
    # the cells line up with the counts exactly at any zoom.
    if gaps is not None and not gaps.empty:
        inside = gaps[(gaps["winner_score"] <= top)
                      & (gaps["loser_score"] <= max(losers))]
        if not inside.empty:
            flag = np.full((len(losers), len(winners)), np.nan)
            for row in inside.itertuples(index=False):
                flag[int(row.loser_score)][int(row.winner_score)] = 1
            fig.add_trace(go.Heatmap(
                z=flag, x=winners, y=losers,
                colorscale=[[0, NEVER_DARK if dark else NEVER_LIGHT],
                            [1, NEVER_DARK if dark else NEVER_LIGHT]],
                showscale=False, xgap=1, ygap=1, hoverongaps=False,
                hovertemplate="<b>%{x}–%{y}</b><br>never played"
                              "<extra></extra>",
            ))

    fig.add_trace(go.Heatmap(
        z=np.log10(counts), x=winners, y=losers,
        customdata=hover,
        hovertemplate="%{customdata}<extra></extra>",
        colorscale=sequential(dark),
        colorbar=dict(
            title=dict(text="Times played",
                       font=dict(color=t["muted"], size=12)),
            tickvals=[0, 1, 2], ticktext=["1", "10", "100"],
            tickfont=dict(color=t["muted"], size=11), outlinewidth=0,
            thickness=14, len=0.7),
        xgap=1, ygap=1, hoverongaps=False,
    ))

    # Square cells mean the HEIGHT decides the width, so it is derived from
    # the aspect ratio against a typical wide-layout container rather than
    # fixed. Too short and the grid floats in the middle of the page with
    # dead space either side, which is what a flat 760 did to a 62x40 band.
    if height is None:
        height = max(320, min(820, int(1250 * len(losers) / len(winners))))
    fig = _base(fig, dark, None, "Winner's score", "Loser's score",
                height=height, show_legend=False)
    fig.update_xaxes(showgrid=False, dtick=4, constrain="domain",
                     range=[-0.5, len(winners) - 0.5])
    fig.update_yaxes(showgrid=False, dtick=4, constrain="domain",
                     autorange="reversed",
                     scaleanchor="x", scaleratio=1)
    return fig


def scorigami_saturation(df: pd.DataFrame, dark: bool = False) -> go.Figure:
    """The running stock of distinct scorelines.

    One series, so no legend -- the axis names it. The flattening is the
    point: the plausible scorelines get used up, which is why a new one is
    now a rarity rather than a weekly event.
    """
    t = _theme(dark)
    fig = go.Figure(go.Scatter(
        x=df["season"], y=df["unique_total"], mode="lines",
        line=dict(color=t["series"][0], width=2),
        hovertemplate="<b>%{x}</b><br>%{y:,} distinct scorelines"
                      "<extra></extra>",
    ))
    fig = _base(fig, dark, None, "Season", "Distinct scorelines",
                height=340, show_legend=False)
    return fig


def scorigami_new_per_season(df: pd.DataFrame, dark: bool = False
                             ) -> go.Figure:
    """New scorelines per season: the same story as a rate."""
    t = _theme(dark)
    fig = go.Figure(go.Bar(
        x=df["season"], y=df["new_scorelines"],
        marker=dict(color=t["series"][0]),
        hovertemplate="<b>%{x}</b><br>%{y} new<extra></extra>",
    ))
    fig = _base(fig, dark, None, "Season", "New scorelines",
                height=300, show_legend=False)
    return fig
