"""Separate attack and defence ratings for every club.

Elo answers one question -- how good is this club? -- with one number. That
cannot distinguish the 1960s St George side that won by keeping everyone out
from a modern team that wins shootouts. Two ratings can.

This is a points-based rating system rather than Elo, and the difference is
deliberate. Elo is logistic and works on win/loss; here the quantity being
predicted is a *score*, so the ratings are additive and carried in points:

    expected_home_score = league_mean + attack_home - defence_away + home_bonus
    expected_away_score = league_mean + attack_away - defence_home

A club with attack +8 scores eight more points than average against an
average defence. A club with defence +6 concedes six fewer. The units are
points, which makes the ratings readable in a way an Elo number is not.

After each match both sides are updated by how far the real scores were from
those expectations:

    error = actual_home_score - expected_home_score
    attack_home  += k * error        scored more than expected
    defence_away -= k * error        conceded more than expected

Win probabilities come from the expected margin, through a normal CDF scaled
by the residual spread of margins -- so the model remains comparable to Elo
on Brier and skill.

Two things are era-normalised, both strictly from preceding seasons so no
season is fitted on its own results:

**The league scoring rate.** A try was worth three points until 1983 and
four after, and scoring rose for other reasons besides. Ratings are relative
to the recent mean, so a +8 attack means the same thing in 1950 and 2026
even though the raw scores do not.

**The margin spread.** How much a given expected margin should move a win
probability depends on how variable margins are, and that has changed too.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .elo import rolling_home_advantage
from .teams import ClubResolver

log = logging.getLogger(__name__)

# Fallbacks for seasons with no history behind them. Both are roughly the
# long-run figures for this competition and are replaced as soon as there
# are enough preceding seasons to measure.
DEFAULT_LEAGUE_MEAN = 16.0     # points per team per match
DEFAULT_MARGIN_SD = 14.0       # spread of actual minus expected margin


@dataclass
class AttackDefenceConfig:
    """Defaults come from a grid search scored on held-out seasons
    (scratch_tune_ad.py), not from convention.

    k_factor 0.06 is a clean interior minimum: held-out Brier reads 0.22046
    at 0.04, 0.21991 at 0.06 and 0.22040 at 0.08. The Murphy decomposition
    says this is not a calibration choice -- reliability FALLS as k rises to
    0.06 (0.00169 -> 0.00052), so the model is not overconfident there. What
    improves is resolution, which peaks around the same place.

    season_regression 0.30 is flat: 0.15 through 0.35 spans 0.0004 Brier,
    well inside noise at ~3,200 held-out matches. A round number in the
    middle of that range is as defensible as the grid's argmin, and chasing
    the difference would be fitting the sample."""

    k_factor: float = 0.06
    season_regression: float = 0.30

    # Home advantage in POINTS here, not rating points: the model predicts
    # scores, so the adjustment has to be in the same units. Derived per
    # season from the preceding ten, like the Elo version.
    home_advantage_mode: str = "rolling"       # fixed | rolling
    home_advantage_points: float = 3.0
    home_advantage_window: int = 10

    # Trailing windows for era normalisation.
    scoring_window: int = 10
    margin_sd_window: int = 10
    min_window_matches: int = 200

    # A club with no predecessors starts slightly below average on both.
    expansion_attack: float = -2.0
    expansion_defence: float = -2.0

    seed_from_predecessors: bool = True


def _trailing_mean(per_season: pd.DataFrame, column: str, weight: str,
                   window: int, min_matches: int, default: float
                   ) -> dict[int, float]:
    """Weighted mean of `column` over the `window` seasons before each one."""
    seasons = sorted(per_season.index)
    out: dict[int, float] = {}
    for season in seasons:
        prior = [s for s in seasons if season - window <= s < season]
        if not prior:
            out[season] = default
            continue
        block = per_season.loc[prior]
        total = float(block[weight].sum())
        if total < min_matches:
            out[season] = default
            continue
        out[season] = float((block[column] * block[weight]).sum() / total)
    return out


def league_scoring_rate(fct_match: pd.DataFrame, window: int = 10,
                        min_matches: int = 200,
                        default: float = DEFAULT_LEAGUE_MEAN) -> dict[int, float]:
    """Mean points per team per match, from the seasons before each one.

    Backward-looking on purpose: normalising a season by its own scoring
    rate would leak information from the matches being predicted.
    """
    played = fct_match[fct_match["result_type"].eq("played")]
    if played.empty:
        return {}

    per_season = played.assign(
        _points=(played["home_score"] + played["away_score"]) / 2.0,
    ).groupby("season").agg(mean_points=("_points", "mean"),
                            matches=("_points", "size"))
    return _trailing_mean(per_season, "mean_points", "matches",
                          window, min_matches, default)


def margin_spread(residuals: pd.DataFrame, window: int = 10,
                  min_matches: int = 200,
                  default: float = DEFAULT_MARGIN_SD) -> dict[int, float]:
    """Standard deviation of margin error, from the seasons before each one."""
    if residuals.empty:
        return {}
    per_season = residuals.groupby("season").agg(
        sd=("margin_error", lambda s: float(np.std(s, ddof=1)) if len(s) > 1
            else default),
        matches=("margin_error", "size"))
    return _trailing_mean(per_season, "sd", "matches",
                          window, min_matches, default)


@dataclass
class ADState:
    attack: dict[str, float] = field(default_factory=dict)
    defence: dict[str, float] = field(default_factory=dict)
    games: dict[str, int] = field(default_factory=dict)


class AttackDefenceModel:
    """Points-based attack and defence ratings, walked through history."""

    def __init__(self, resolver: ClubResolver,
                 config: AttackDefenceConfig | None = None):
        self.resolver = resolver
        self.cfg = config or AttackDefenceConfig()

        self._predecessors: dict[str, list[str]] = {}
        for edge in resolver.lineage:
            if edge.relation in {"merged_into", "participated_in"}:
                self._predecessors.setdefault(edge.to_club_id, []).append(
                    edge.from_club_id)

    # -- seeding -----------------------------------------------------------

    def _seed(self, club_id: str, state: ADState) -> tuple[float, float]:
        """A joint venture inherits its predecessors' strength even where it
        does not inherit their record -- it fielded their players."""
        preds = self._predecessors.get(club_id, [])
        if self.cfg.seed_from_predecessors and preds:
            rated = [(state.attack[p], state.defence[p],
                      state.games.get(p, 1))
                     for p in preds if p in state.attack]
            if rated:
                total = sum(w for _, _, w in rated)
                return (sum(a * w for a, _, w in rated) / total,
                        sum(d * w for _, d, w in rated) / total)
        return self.cfg.expansion_attack, self.cfg.expansion_defence

    # -- the walk ----------------------------------------------------------

    def run(self, fct_match: pd.DataFrame) -> pd.DataFrame:
        """One row per club per match, with ratings before and after.

        Two passes: the first produces margin errors so the spread can be
        estimated per era, the second converts expected margins into win
        probabilities using it. Both use only preceding seasons.
        """
        cfg = self.cfg
        played = fct_match[fct_match["result_type"].eq("played")].copy()
        played = played.sort_values(["season", "match_seq", "match_id"])
        if played.empty:
            return pd.DataFrame()

        scoring = league_scoring_rate(fct_match, cfg.scoring_window,
                                      cfg.min_window_matches)
        if cfg.home_advantage_mode == "rolling":
            # Rating points from the Elo derivation, converted to a points
            # bonus via the average margin of recent home wins.
            home_points = self._rolling_home_points(fct_match)
        else:
            home_points = {}

        rows = self._walk(played, scoring, home_points)
        if rows.empty:
            return rows

        home_rows = rows[rows["is_home"]]
        spread = margin_spread(
            home_rows[["season", "margin_error"]],
            cfg.margin_sd_window, cfg.min_window_matches)

        sd = rows["season"].map(spread).fillna(DEFAULT_MARGIN_SD)
        rows["margin_sd"] = sd.round(2)
        rows["win_probability"] = [
            _normal_cdf(em / s) if s > 0 else 0.5
            for em, s in zip(rows["expected_margin"], sd)
        ]
        rows["win_probability"] = rows["win_probability"].round(4)

        log.info("attack/defence: %s club-match rows, %s clubs rated",
                 f"{len(rows):,}", rows["club_id"].nunique())
        return rows

    def _rolling_home_points(self, fct_match: pd.DataFrame) -> dict[int, float]:
        """Home advantage in points per season, from preceding seasons only."""
        played = fct_match[fct_match["result_type"].eq("played")]
        if "is_neutral_venue" in played.columns:
            played = played[~played["is_neutral_venue"].fillna(False)]
        if played.empty:
            return {}
        per_season = played.groupby("season").agg(
            mean_margin=("margin", "mean"), matches=("margin", "size"))
        return _trailing_mean(per_season, "mean_margin", "matches",
                              self.cfg.home_advantage_window,
                              self.cfg.min_window_matches,
                              self.cfg.home_advantage_points)

    def _walk(self, played: pd.DataFrame, scoring: dict[int, float],
              home_points: dict[int, float]) -> pd.DataFrame:
        cfg = self.cfg
        state = ADState()
        rows: list[dict] = []
        current_season: int | None = None

        for match in played.itertuples(index=False):
            home, away = match.home_club_id, match.away_club_id
            if not home or not away or pd.isna(home) or pd.isna(away):
                continue

            if current_season is not None and match.season != current_season:
                self._regress(state)
            current_season = match.season

            mean_points = scoring.get(match.season, DEFAULT_LEAGUE_MEAN)
            bonus = home_points.get(match.season, cfg.home_advantage_points)
            if getattr(match, "is_neutral_venue", False):
                bonus = 0.0

            for club in (home, away):
                if club not in state.attack:
                    a, d = self._seed(club, state)
                    state.attack[club], state.defence[club] = a, d

            # Half the bonus to each side, so the expected total is unchanged
            # and only the expected margin shifts.
            exp_home = (mean_points + state.attack[home]
                        - state.defence[away] + bonus / 2.0)
            exp_away = (mean_points + state.attack[away]
                        - state.defence[home] - bonus / 2.0)

            err_home = match.home_score - exp_home
            err_away = match.away_score - exp_away

            before = {c: (state.attack[c], state.defence[c])
                      for c in (home, away)}

            state.attack[home] += cfg.k_factor * err_home
            state.defence[away] -= cfg.k_factor * err_home
            state.attack[away] += cfg.k_factor * err_away
            state.defence[home] -= cfg.k_factor * err_away
            for club in (home, away):
                state.games[club] = state.games.get(club, 0) + 1

            expected_margin = exp_home - exp_away
            actual_margin = match.home_score - match.away_score

            for club, opp, is_home, exp_for, exp_against in (
                (home, away, True, exp_home, exp_away),
                (away, home, False, exp_away, exp_home),
            ):
                a0, d0 = before[club]
                rows.append({
                    "match_id": match.match_id,
                    "season": match.season,
                    "match_date": match.match_date,
                    "match_seq": match.match_seq,
                    "club_id": club,
                    "opponent_club_id": opp,
                    "is_home": is_home,
                    "is_finals": bool(match.is_finals),
                    "attack_before": round(a0, 2),
                    "defence_before": round(d0, 2),
                    "attack_after": round(state.attack[club], 2),
                    "defence_after": round(state.defence[club], 2),
                    "rating_before": round(a0 + d0, 2),
                    "rating_after": round(state.attack[club]
                                          + state.defence[club], 2),
                    "expected_for": round(exp_for, 2),
                    "expected_against": round(exp_against, 2),
                    "points_for": (match.home_score if is_home
                                   else match.away_score),
                    "points_against": (match.away_score if is_home
                                       else match.home_score),
                    "expected_margin": round(
                        expected_margin if is_home else -expected_margin, 2),
                    "margin": actual_margin if is_home else -actual_margin,
                    "margin_error": round(
                        (actual_margin - expected_margin) if is_home
                        else -(actual_margin - expected_margin), 2),
                    "league_mean_points": round(mean_points, 2),
                    "home_advantage_points": round(bonus, 2),
                })

        df = pd.DataFrame(rows)
        if not df.empty:
            for col in ("club_id", "opponent_club_id"):
                df[col] = df[col].astype("string")
            for col in ("match_id", "season", "match_seq", "points_for",
                        "points_against", "margin"):
                df[col] = df[col].astype("Int64")
        return df

    def _regress(self, state: ADState) -> None:
        """Pull both ratings toward average between seasons."""
        r = self.cfg.season_regression
        if r <= 0:
            return
        for club in state.attack:
            state.attack[club] *= (1 - r)
            state.defence[club] *= (1 - r)


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


# ---------------------------------------------------------------------------
# Derived tables
# ---------------------------------------------------------------------------


def build_ad_season(history: pd.DataFrame) -> pd.DataFrame:
    """Each club's attack and defence at the end of every season it played."""
    if history.empty:
        return history

    out = (history.sort_values(["season", "match_seq"])
           .groupby(["season", "club_id"], as_index=False)
           .agg(attack=("attack_after", "last"),
                defence=("defence_after", "last"),
                matches=("match_id", "count"),
                points_for=("points_for", "sum"),
                points_against=("points_against", "sum")))
    out["rating"] = (out["attack"] + out["defence"]).round(2)
    out["attack_rank"] = (out.groupby("season")["attack"]
                          .rank(ascending=False, method="min").astype("Int64"))
    out["defence_rank"] = (out.groupby("season")["defence"]
                           .rank(ascending=False, method="min").astype("Int64"))
    out["overall_rank"] = (out.groupby("season")["rating"]
                           .rank(ascending=False, method="min").astype("Int64"))
    return out.sort_values(["season", "rating"], ascending=[True, False]) \
              .reset_index(drop=True)


def best_by_dimension(ad_season: pd.DataFrame, resolver: ClubResolver,
                      dimension: str = "attack", top: int = 15) -> pd.DataFrame:
    """The strongest club-seasons on one dimension.

    `attack` and `defence` answer different questions, which is the whole
    reason for splitting them: the best defensive season in the sport's
    history need not come from a side that won the premiership.
    """
    if ad_season.empty:
        return ad_season
    out = ad_season.nlargest(top, dimension)[
        ["season", "club_id", "attack", "defence", "rating", "matches",
         "points_for", "points_against"]].copy()
    out["club_name"] = out["club_id"].map(
        lambda c: resolver.clubs[c].club_name if c in resolver.clubs else c)
    return out.reset_index(drop=True)
