"""Elo ratings for every club, computed from match results back to 1908.

Elo is a running estimate of strength. Each club starts somewhere, and after
every match the winner takes points from the loser -- more when the result
was a surprise, fewer when it was expected. Nothing is needed beyond results,
which is why it works across a century where almost no other statistic was
recorded consistently.

Defaults, and why:

Defaults are the outcome of a grid search scored on held-out seasons
(scratch_tune.py), not convention:

  initial_rating   1500   conventional centre of the scale
  expansion_start  1400   a genuinely new club is below average, and the
                          record bears that out
  k_factor           12   TUNED. A clean interior minimum: Brier rises on
                          both sides (0.2222 at k=8, 0.2214 at k=12, 0.2233
                          at k=16). Lower than the usual 20 because the
                          margin multiplier already multiplies the effective
                          K by about 2.5 on rugby league scorelines. Pushing
                          it lower compresses the rating scale until the
                          model is visibly under-confident.
  finals_k_mult     1.25  finals matter more
  home_advantage     50   the fallback for seasons with no history behind
                          them. DERIVED, not borrowed: ~57% home wins over
                          the century, and 400*log10(.57/.43) = 49
  home_advantage    roll- TUNED. Home advantage has halved over the century,
    _mode             ing from ~91 rating points in the 1930s to ~45 today, so
                          no single constant fits. A fixed 50 scores well on
                          recent seasons but leaves a +0.024 bias across
                          1930+; re-deriving it each season cuts that to
                          +0.003 and costs nothing on recent form.
  season_regression 0.25  each club moves a quarter of the way back to 1500
                          between seasons -- squads turn over, and without it
                          a dominant era never decays

Margin of victory scales the update, with a dampener so that a strong club
beating a weak one by 40 gains less than a weak club doing the same. Without
it, ratings run away.

Two rules come from the reference tables rather than the maths:

* A club that inherits another's history (the Dragons) continues its rating.
* A club formed from others without inheriting their record (Wests Tigers)
  still inherits their *strength*, seeded from the weighted mean of its
  predecessors' final ratings. A joint venture is not an expansion side on
  the field, whatever the honour roll says.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .teams import ClubResolver

log = logging.getLogger(__name__)


@dataclass
class EloConfig:
    initial_rating: float = 1500.0
    expansion_start: float = 1400.0
    k_factor: float = 12.0
    finals_k_mult: float = 1.25
    home_advantage: float = 50.0

    # "fixed" uses home_advantage for all 119 seasons. "rolling" recomputes
    # it each season from the preceding `home_advantage_window` seasons,
    # because the advantage has shrunk measurably over the century: the
    # value that fits 2011+ leaves a +0.024 bias across 1930+, and the
    # value that fits 1930+ over-predicts home wins today. Strictly
    # backward-looking, so no season is fitted using its own results.
    home_advantage_mode: str = "rolling"     # fixed | rolling
    home_advantage_window: int = 10          # seasons
    home_advantage_min_matches: int = 200    # else fall back to the fixed value
    season_regression: float = 0.25
    regress_to: float = 1500.0

    # Margin-of-victory scaling. Set `use_margin` False for classic Elo,
    # where a one-point win counts the same as a forty-point one.
    use_margin: bool = True
    mov_dampener: float = 2.2

    # Seed a new joint venture from its predecessors' strength.
    seed_from_predecessors: bool = True


def expected_score(rating_a: float, rating_b: float) -> float:
    """Probability that A beats B, on the standard 400-point scale."""
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def margin_multiplier(margin: int, rating_diff: float, cfg: EloConfig) -> float:
    """Scale the update by winning margin, dampened by how expected it was.

    Without the dampener, strong clubs run away: they beat weak clubs by a
    lot, gain heavily for it, and so are predicted to win by even more.
    `rating_diff` is the winner's advantage going in, so a favourite's
    blowout is worth less than an underdog's.
    """
    if not cfg.use_margin:
        return 1.0
    d = cfg.mov_dampener
    return math.log(abs(margin) + 1.0) * (d / (rating_diff * 0.001 + d))


def home_advantage_from_win_rate(p: float) -> float:
    """Rating points equivalent to a home win rate of `p`.

    The inverse of the Elo expectation: if home sides win 57% of matches
    between otherwise equal clubs, that is worth 400*log10(.57/.43) ~= 49
    points. This is how the default of 50 was arrived at, rather than
    borrowing a figure from another sport.
    """
    p = min(max(p, 1e-6), 1 - 1e-6)
    return 400.0 * math.log10(p / (1 - p))


def rolling_home_advantage(fct_match: pd.DataFrame, window: int = 10,
                           min_matches: int = 200,
                           default: float = 50.0) -> dict[int, float]:
    """Home advantage for each season, derived from the seasons before it.

    Only prior seasons are used, so a season is never fitted on its own
    results -- which would be leakage, and would flatter the model exactly
    where it is being measured. Early seasons, and any window too thin to
    estimate from, fall back to `default`.
    """
    played = fct_match[fct_match["result_type"].eq("played")]
    # Matches on neutral ground say nothing about home advantage, and
    # including them drags the estimate toward zero.
    if "is_neutral_venue" in played.columns:
        played = played[~played["is_neutral_venue"].fillna(False)]
    if played.empty:
        return {}

    margin = played["margin"]
    per_season = played.assign(
        _win=(margin > 0).astype(float),
        _draw=(margin == 0).astype(float),
    ).groupby("season").agg(wins=("_win", "sum"),
                            draws=("_draw", "sum"),
                            matches=("_win", "size"))

    seasons = sorted(per_season.index)
    out: dict[int, float] = {}
    for season in seasons:
        prior = [s for s in seasons if season - window <= s < season]
        if not prior:
            out[season] = default
            continue
        block = per_season.loc[prior]
        total = float(block["matches"].sum())
        if total < min_matches:
            out[season] = default
            continue
        # A draw counts as half a home win, matching how the walk scores it.
        rate = float(block["wins"].sum() + 0.5 * block["draws"].sum()) / total
        out[season] = home_advantage_from_win_rate(rate)
    return out


@dataclass
class EloState:
    """Ratings as at a point in the walk through history."""

    ratings: dict[str, float] = field(default_factory=dict)
    games: dict[str, int] = field(default_factory=dict)

    def get(self, club_id: str, default: float) -> float:
        return self.ratings.get(club_id, default)


class EloModel:
    def __init__(self, resolver: ClubResolver, config: EloConfig | None = None):
        self.resolver = resolver
        self.cfg = config or EloConfig()

        # Predecessor clubs, from any lineage edge -- strength transfers even
        # where the record does not.
        self._predecessors: dict[str, list[str]] = {}
        for edge in resolver.lineage:
            if edge.relation in {"merged_into", "participated_in"}:
                self._predecessors.setdefault(edge.to_club_id, []).append(
                    edge.from_club_id)

    # -- seeding -----------------------------------------------------------

    def _starting_rating(self, club_id: str, state: EloState,
                         history: dict[str, int]) -> float:
        """Where a club first appears on the scale."""
        preds = self._predecessors.get(club_id, [])
        if self.cfg.seed_from_predecessors and preds:
            rated = [(state.ratings[p], history.get(p, 1))
                     for p in preds if p in state.ratings]
            if rated:
                total = sum(w for _, w in rated)
                return sum(r * w for r, w in rated) / total

        # No predecessors: a genuine expansion club starts below average.
        return self.cfg.expansion_start

    # -- the walk ----------------------------------------------------------

    def run(self, fct_match: pd.DataFrame) -> pd.DataFrame:
        """One row per club per match, with ratings before and after.

        `fct_match` must be premiership matches only, ordered by season then
        `match_seq` -- the mart builder provides exactly that.
        """
        cfg = self.cfg
        state = EloState()
        history: dict[str, int] = {}
        rows: list[dict] = []
        current_season: int | None = None

        played = fct_match[fct_match["result_type"].eq("played")].copy()
        played = played.sort_values(["season", "match_seq", "match_id"])

        if cfg.home_advantage_mode == "rolling":
            per_season_home = rolling_home_advantage(
                fct_match,
                window=cfg.home_advantage_window,
                min_matches=cfg.home_advantage_min_matches,
                default=cfg.home_advantage,
            )
        else:
            per_season_home = {}

        for match in played.itertuples(index=False):
            home, away = match.home_club_id, match.away_club_id
            if not home or not away or pd.isna(home) or pd.isna(away):
                continue

            # Between seasons, pull every club back toward the mean.
            if current_season is not None and match.season != current_season:
                self._regress(state)
            current_season = match.season
            home_adv = per_season_home.get(match.season, cfg.home_advantage)
            # Nobody is at home at a neutral venue, so the bonus does not
            # apply -- grand finals above all, where it would systematically
            # favour whichever side the source happens to list first.
            if getattr(match, "is_neutral_venue", False):
                home_adv = 0.0

            for club in (home, away):
                if club not in state.ratings:
                    state.ratings[club] = self._starting_rating(
                        club, state, history)

            home_before = state.ratings[home]
            away_before = state.ratings[away]

            # Home advantage applies to the prediction, not the rating.
            exp_home = expected_score(home_before + home_adv, away_before)
            margin = int(match.margin)
            actual_home = 0.5 if margin == 0 else (1.0 if margin > 0 else 0.0)

            k = cfg.k_factor * (cfg.finals_k_mult if match.is_finals else 1.0)

            if margin == 0:
                mult = 1.0
            else:
                winner_edge = (
                    (home_before + home_adv) - away_before
                    if margin > 0
                    else away_before - (home_before + home_adv)
                )
                mult = margin_multiplier(margin, winner_edge, cfg)

            change = k * mult * (actual_home - exp_home)
            state.ratings[home] = home_before + change
            state.ratings[away] = away_before - change
            history[home] = history.get(home, 0) + 1
            history[away] = history.get(away, 0) + 1

            for club, before, after, opp, opp_before, is_home, win_prob in (
                (home, home_before, state.ratings[home], away, away_before,
                 True, exp_home),
                (away, away_before, state.ratings[away], home, home_before,
                 False, 1 - exp_home),
            ):
                rows.append({
                    "match_id": match.match_id,
                    "season": match.season,
                    "match_date": match.match_date,
                    "match_seq": match.match_seq,
                    "club_id": club,
                    "opponent_club_id": opp,
                    "is_home": is_home,
                    "is_finals": bool(match.is_finals),
                    "rating_before": round(before, 2),
                    "rating_after": round(after, 2),
                    "rating_change": round(after - before, 2),
                    "opponent_rating_before": round(opp_before, 2),
                    "win_probability": round(win_prob, 4),
                    "home_advantage": round(home_adv, 1),
                    "margin": margin if is_home else -margin,
                })

        df = pd.DataFrame(rows)
        if not df.empty:
            df["club_id"] = df["club_id"].astype("string")
            df["opponent_club_id"] = df["opponent_club_id"].astype("string")
            for col in ("match_id", "season", "match_seq", "margin"):
                df[col] = df[col].astype("Int64")
        log.info("elo: %s club-match rows, %s clubs rated",
                 f"{len(df):,}", len(state.ratings))
        return df

    def _regress(self, state: EloState) -> None:
        r = self.cfg.season_regression
        if r <= 0:
            return
        for club, rating in state.ratings.items():
            state.ratings[club] = rating + (self.cfg.regress_to - rating) * r


# ---------------------------------------------------------------------------
# Derived tables
# ---------------------------------------------------------------------------


def build_elo_season(elo_history: pd.DataFrame) -> pd.DataFrame:
    """Each club's rating at the end of every season it played."""
    if elo_history.empty:
        return elo_history

    last = (elo_history.sort_values(["season", "match_seq"])
            .groupby(["season", "club_id"], as_index=False)
            .agg(rating=("rating_after", "last"),
                 rating_start=("rating_before", "first"),
                 matches=("match_id", "count"),
                 peak=("rating_after", "max"),
                 trough=("rating_after", "min")))
    last["rating_change"] = (last["rating"] - last["rating_start"]).round(2)
    last["season_rank"] = (last.groupby("season")["rating"]
                           .rank(ascending=False, method="min").astype("Int64"))
    return last.sort_values(["season", "rating"], ascending=[True, False]) \
               .reset_index(drop=True)


def peak_ratings(elo_history: pd.DataFrame, resolver: ClubResolver,
                 top: int = 20) -> pd.DataFrame:
    """The highest rating each club ever reached, and when."""
    if elo_history.empty:
        return elo_history

    idx = elo_history.groupby("club_id")["rating_after"].idxmax()
    out = elo_history.loc[idx, ["club_id", "season", "match_date",
                                "rating_after"]].copy()
    out = out.rename(columns={"rating_after": "peak_rating"})
    out["club_name"] = out["club_id"].map(
        lambda c: resolver.clubs[c].club_name if c in resolver.clubs else c)
    return out.sort_values("peak_rating", ascending=False).head(top) \
              .reset_index(drop=True)


def biggest_upsets(elo_history: pd.DataFrame, resolver: ClubResolver,
                   top: int = 20) -> pd.DataFrame:
    """Wins by the side the ratings least expected to win."""
    if elo_history.empty:
        return elo_history

    winners = elo_history[elo_history["margin"] > 0].copy()
    winners["club_name"] = winners["club_id"].map(
        lambda c: resolver.clubs[c].club_name if c in resolver.clubs else c)
    winners["opponent_name"] = winners["opponent_club_id"].map(
        lambda c: resolver.clubs[c].club_name if c in resolver.clubs else c)
    return (winners.nsmallest(top, "win_probability")
            [["season", "match_date", "club_name", "opponent_name", "margin",
              "win_probability", "rating_before", "opponent_rating_before"]]
            .reset_index(drop=True))


def calibration(elo_history: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Predicted win probability against what actually happened.

    The honest test of the model: in matches it gave a 70% chance, did the
    favourite win about 70% of the time? Large gaps mean the parameters
    need work, not that the data is wrong.
    """
    if elo_history.empty:
        return elo_history

    df = elo_history[elo_history["is_home"]].copy()
    df["actual"] = (df["margin"] > 0).astype(float)
    df.loc[df["margin"] == 0, "actual"] = 0.5
    df["bucket"] = pd.cut(df["win_probability"], bins=bins)

    out = df.groupby("bucket", observed=True).agg(
        matches=("actual", "size"),
        predicted=("win_probability", "mean"),
        actual=("actual", "mean"),
    ).reset_index()
    out["error"] = (out["actual"] - out["predicted"]).round(4)
    out["predicted"] = out["predicted"].round(4)
    out["actual"] = out["actual"].round(4)
    return out


def build_home_advantage_table(fct_match: pd.DataFrame,
                               config: EloConfig | None = None
                               ) -> pd.DataFrame:
    """Home advantage per season, with the win rate it was derived from.

    Worth a chart of its own: the advantage has roughly halved since the
    1930s, which is a finding the dataset supports directly rather than a
    modelling assumption.
    """
    cfg = config or EloConfig()
    played = fct_match[fct_match["result_type"].eq("played")]
    if "is_neutral_venue" in played.columns:
        played = played[~played["is_neutral_venue"].fillna(False)]
    if played.empty:
        return pd.DataFrame(columns=["season", "matches", "home_win_rate",
                                     "home_advantage_implied",
                                     "home_advantage", "is_derived"])

    margin = played["margin"]
    per_season = played.assign(
        _win=(margin > 0).astype(float),
        _draw=(margin == 0).astype(float),
    ).groupby("season").agg(matches=("_win", "size"),
                            wins=("_win", "sum"),
                            draws=("_draw", "sum")).reset_index()
    per_season["home_win_rate"] = (
        (per_season["wins"] + 0.5 * per_season["draws"])
        / per_season["matches"]).round(4)

    # Two different numbers, previously conflated in one column and easy to
    # misread: what THIS season's own results imply, and the value the model
    # used, which is derived from the ten seasons BEFORE it. Grouping the
    # lagged column by decade and printing it beside the unlagged win rate
    # describes two different decades on one row.
    per_season["home_advantage_implied"] = per_season["home_win_rate"].apply(
        home_advantage_from_win_rate).round(1)

    derived = rolling_home_advantage(
        fct_match, window=cfg.home_advantage_window,
        min_matches=cfg.home_advantage_min_matches,
        default=cfg.home_advantage)
    per_season["home_advantage"] = per_season["season"].map(derived).round(1)

    # False where the window was too thin and the fallback was used.
    per_season["is_derived"] = per_season["home_advantage"].ne(
        cfg.home_advantage)

    per_season["season"] = per_season["season"].astype("Int64")
    per_season["matches"] = per_season["matches"].astype("Int64")
    return per_season[["season", "matches", "home_win_rate",
                       "home_advantage_implied", "home_advantage",
                       "is_derived"]]


def murphy_decomposition(predicted: np.ndarray, actual: np.ndarray,
                         bins: int = 10) -> dict:
    """Split a Brier score into its two causes.

        brier = reliability - resolution + uncertainty

    reliability  calibration error. How far predictions sat from what
                 actually happened in each band. LOWER is better; zero means
                 perfectly honest probabilities.
    resolution   discrimination. How far the outcomes in each band sat from
                 the overall base rate. HIGHER is better; zero means the
                 model separates nothing.
    uncertainty  the base-rate variance of the outcomes. A property of the
                 competition, not the model, and the reason Brier scores
                 cannot be compared across eras of differing evenness.

    Two models can post the same Brier for opposite reasons -- one honest
    but uninformative, the other sharp but overconfident. This says which.
    """
    predicted = np.asarray(predicted, dtype=float)
    actual = np.asarray(actual, dtype=float)
    n = len(actual)
    if n == 0:
        return {}

    base = actual.mean()
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(predicted, edges[1:-1]), 0, bins - 1)

    reliability = resolution = 0.0
    for b in range(bins):
        mask = idx == b
        count = int(mask.sum())
        if not count:
            continue
        mean_pred = predicted[mask].mean()
        mean_act = actual[mask].mean()
        reliability += count / n * (mean_pred - mean_act) ** 2
        resolution += count / n * (mean_act - base) ** 2

    return {
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": float(base * (1 - base)),
        "prediction_sd": float(predicted.std()),
    }


def evaluate(elo_history: pd.DataFrame, from_season: int | None = None,
             to_season: int | None = None) -> dict:
    """Score the predictions over a window of seasons.

    `from_season` matters: the first decades are burn-in, when clubs are
    still being seeded and every rating is near its starting value, so
    scoring them flatters nothing and tells you little. Holding out recent
    seasons and scoring only those is the closer test of whether the
    parameters generalise.

    bias is the headline diagnostic: the signed gap between what the model
    predicted on average and what actually happened. Positive means home
    sides win more often than the model expects, which is a home-advantage
    problem rather than noise.
    """
    df = elo_history[elo_history["is_home"]].copy()
    if from_season is not None:
        df = df[df["season"] >= from_season]
    if to_season is not None:
        df = df[df["season"] <= to_season]
    if df.empty:
        return {"matches": 0}

    predicted = np.asarray(df["win_probability"], dtype=float)
    actual = np.where(df["margin"].to_numpy() > 0, 1.0, 0.0)
    actual[df["margin"].to_numpy() == 0] = 0.5

    clipped = np.clip(predicted, 1e-12, 1 - 1e-12)
    log_loss = -(actual * np.log(clipped)
                 + (1 - actual) * np.log(1 - clipped)).mean()

    decided = actual != 0.5
    correct = ((predicted > 0.5) == (actual > 0.5))[decided]

    out = {
        "matches": int(len(df)),
        "brier": float(((predicted - actual) ** 2).mean()),
        "log_loss": float(log_loss),
        "accuracy": float(correct.mean()) if decided.any() else float("nan"),
        "mean_predicted": float(predicted.mean()),
        "mean_actual": float(actual.mean()),
        "bias": float(actual.mean() - predicted.mean()),
    }
    out.update(murphy_decomposition(predicted, actual))
    return out


def brier_score(elo_history: pd.DataFrame) -> float:
    """Mean squared error of the predictions. Lower is better.

    0.25 is what you get by guessing 50% every time, so anything above that
    means the model is worse than useless.
    """
    df = elo_history[elo_history["is_home"]]
    if df.empty:
        return float("nan")
    actual = (df["margin"] > 0).astype(float)
    actual[df["margin"] == 0] = 0.5
    return float(((df["win_probability"] - actual) ** 2).mean())
