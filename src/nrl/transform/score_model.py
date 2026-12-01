"""A fitted score model: full score distributions, not just win probabilities.

Elo and the attack/defence ratings both update match by match. This is a
different kind of model -- club parameters are *fitted* by maximum likelihood
over a window of past seasons, in the tradition of Dixon and Coles' football
model, adapted for rugby league.

    log(expected home score) = baseline + attack_home + leak_away + home_adv
    log(expected away score) = baseline + attack_away + leak_home

Multiplicative rather than additive, because scores cannot be negative and a
good attack scales a weak defence's concessions rather than adding to them.

What it buys over the other two models is a distribution. Once each side has
an expected score and a dispersion, the whole joint distribution of
scorelines follows, so questions the other models cannot touch become
arithmetic:

    the chance of a draw
    the chance of a win by 13 or more
    the most likely scoreline
    the expected margin, and how uncertain it is

**Fitting.** A Poisson GLM with log link, fitted by iteratively reweighted
least squares on a design matrix of per-club attack and defence indicators
plus a home term. Ridge-regularised, which handles both the identifiability
of club effects (they are only defined up to a shift) and clubs with few
matches in the window. numpy only -- no optimiser dependency.

**Dispersion.** Rugby league scores are overdispersed relative to Poisson,
because points arrive in lumps of 4, 2 and 1 rather than singly. The mean
structure is fitted as Poisson; the predictive distribution is then widened
to a negative binomial whose dispersion is estimated from the Pearson
residuals. Treating the spread as Poisson would make every probability
overconfident.

**No low-score correction.** Dixon-Coles adjusts the 0-0, 1-0 and 1-1 cells,
where football scores clump and the independence assumption fails. Rugby
league scores average around 20 a side, so that correction addresses a
problem this competition does not have.

**Backward-looking.** Parameters for a season are fitted only on matches
before it, with exponential time decay so recent form counts for more. No
season is ever fitted on its own results.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .teams import ClubResolver

log = logging.getLogger(__name__)

# Scores above this are vanishingly rare; the support has to stop somewhere.
MAX_SCORE = 90


@dataclass
class ScoreModelConfig:
    """Defaults are starting points. scratch_tune_score.py searches them the
    same way the other two models were searched."""

    # Seasons of history each fit may draw on.
    window: int = 8

    # Exponential time decay, in half-lives measured in seasons. Smaller
    # means the fit forgets faster. Dixon-Coles weight recent matches more
    # because squads turn over.
    half_life_seasons: float = 2.0

    # Ridge penalty on club effects. Club attack and defence are only
    # identified up to a shift, so some penalty is required; it also keeps
    # clubs with a handful of matches from taking extreme values.
    ridge: float = 1.0

    # IRLS
    max_iter: int = 40
    tolerance: float = 1e-7

    # Shrink the fitted club effects before predicting with them.
    #
    # The fit estimates what a club's strength WAS over the window. Using
    # that unchanged as a forecast ignores that strength drifts: squads turn
    # over, and a dominant side is usually less dominant next year. Without
    # this the model is badly overconfident -- in the first version, matches
    # it gave under 12% were won a third of the time.
    #
    # This is the counterpart of season_regression in the other two models,
    # which pull ratings toward average between seasons. 1.0 disables it.
    prediction_shrinkage: float = 0.80

    # How often to refit within a season, in rounds. Fitting once at the
    # start freezes the model for the whole year, so it never sees current
    # form -- which is most of why its discrimination trailed the two
    # match-by-match models. Each refit uses only matches already played.
    # None fits once per season.
    refit_every_rounds: int | None = 4

    # Widen the predictive distribution to match observed overdispersion.
    use_negative_binomial: bool = True
    min_window_matches: int = 150

    # Used before there is any history to fit on.
    fallback_mean: float = 16.0


# ---------------------------------------------------------------------------
# Distributions
# ---------------------------------------------------------------------------


def nb_log_pmf(support: np.ndarray, mean: float, alpha: float) -> np.ndarray:
    """Negative binomial (NB2) log pmf: variance = mean + alpha * mean^2.

    alpha of zero is Poisson, which is the limit as the extra variance
    vanishes.
    """
    mean = max(mean, 1e-9)
    if alpha <= 1e-9:
        return (support * math.log(mean) - mean
                - np.array([math.lgamma(k + 1) for k in support]))

    r = 1.0 / alpha
    p = r / (r + mean)
    lg_r = math.lgamma(r)
    return np.array([
        math.lgamma(k + r) - lg_r - math.lgamma(k + 1)
        + r * math.log(p) + k * math.log1p(-p)
        for k in support
    ])


def score_pmf(mean: float, alpha: float,
              max_score: int = MAX_SCORE) -> np.ndarray:
    support = np.arange(max_score + 1)
    pmf = np.exp(nb_log_pmf(support, mean, alpha))
    total = pmf.sum()
    return pmf / total if total > 0 else pmf


def outcome_probabilities(home_mean: float, away_mean: float, alpha: float,
                          max_score: int = MAX_SCORE) -> dict:
    """Win, draw and loss probabilities, plus margin facts.

    Computed from cumulative sums rather than a full joint matrix: the
    independence assumption makes P(home wins) a single pass over the home
    support against the away CDF.
    """
    home = score_pmf(home_mean, alpha, max_score)
    away = score_pmf(away_mean, alpha, max_score)
    away_cdf = np.cumsum(away)

    # P(away < i) = CDF(i-1); shift by one, with zero at i = 0.
    away_below = np.concatenate(([0.0], away_cdf[:-1]))
    p_home = float((home * away_below).sum())
    p_draw = float((home * away).sum())
    p_away = max(0.0, 1.0 - p_home - p_draw)

    support = np.arange(max_score + 1)
    # P(margin >= 13), a comfortable win -- two converted tries clear.
    away_at_or_below = np.array([
        away_cdf[i - 13] if i - 13 >= 0 else 0.0 for i in support])
    p_by_13 = float((home * away_at_or_below).sum())

    return {
        "p_home_win": round(p_home, 4),
        "p_draw": round(p_draw, 4),
        "p_away_win": round(p_away, 4),
        # What a Brier score is actually measured against: a draw counts as
        # half a win, so the comparable forecast is P(win) + P(draw)/2, not
        # P(win). Omitting the draw term understates every prediction by
        # half the draw probability -- about 0.015 modern, more in the eras
        # that drew often -- and shows up as a uniform positive bias in
        # every calibration bucket.
        #
        # The other two models get this for free: Elo's expected score
        # already counts a draw as half, and the attack/defence model reads
        # P(margin > 0) off a continuous normal, which splits the draw mass
        # evenly. A discrete score distribution does not.
        "p_home_win_or_half_draw": round(p_home + 0.5 * p_draw, 4),
        "p_home_by_13": round(p_by_13, 4),
        "expected_home_score": round(float((home * support).sum()), 2),
        "expected_away_score": round(float((away * support).sum()), 2),
    }


def margin_distribution(home_mean: float, away_mean: float, alpha: float,
                        max_score: int = MAX_SCORE) -> pd.DataFrame:
    """P(margin = m) across the plausible range.

    Not stored for every match -- the fitted parameters are, and this
    reconstructs any distribution question on demand.
    """
    home = score_pmf(home_mean, alpha, max_score)
    away = score_pmf(away_mean, alpha, max_score)
    joint = np.outer(home, away)
    margins = np.arange(-max_score, max_score + 1)
    probs = np.array([np.trace(joint, offset=-m) if m >= 0
                      else np.trace(joint, offset=-m) for m in margins])
    # trace(offset=-m) sums cells where home - away == m
    keep = probs > 1e-6
    return pd.DataFrame({"margin": margins[keep],
                         "probability": probs[keep].round(6)})


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


@dataclass
class ScoreFit:
    """Fitted parameters for one point in time."""

    season: int
    baseline: float
    home_advantage: float
    attack: dict[str, float]
    defence: dict[str, float]
    alpha: float
    matches: int
    converged: bool

    shrinkage: float = 1.0

    def means(self, home_club: str, away_club: str,
              neutral: bool = False) -> tuple[float, float]:
        """Expected scores for a fixture. Unknown clubs sit at the baseline.

        Club effects are shrunk toward zero by `shrinkage`, because the fit
        describes the past and the prediction is about the future.
        """
        bonus = 0.0 if neutral else self.home_advantage
        k = self.shrinkage
        home = math.exp(self.baseline
                        + k * self.attack.get(home_club, 0.0)
                        + k * self.defence.get(away_club, 0.0)
                        + bonus / 2.0)
        away = math.exp(self.baseline
                        + k * self.attack.get(away_club, 0.0)
                        + k * self.defence.get(home_club, 0.0)
                        - bonus / 2.0)
        return home, away


def _long_form(matches: pd.DataFrame) -> pd.DataFrame:
    """Two rows per match: each club's score, and who it was against."""
    rows = []
    for side, other, is_home in (("home", "away", 1), ("away", "home", 0)):
        block = pd.DataFrame({
            "score": matches[f"{side}_score"].to_numpy(),
            "attack_club": matches[f"{side}_club_id"].to_numpy(),
            "defence_club": matches[f"{other}_club_id"].to_numpy(),
            "season": matches["season"].to_numpy(),
            "is_home": is_home,
        })
        if "is_neutral_venue" in matches.columns:
            neutral = matches["is_neutral_venue"].fillna(False).to_numpy()
            # At a neutral venue neither side is at home.
            block["is_home"] = np.where(neutral, 0.5, is_home)
        rows.append(block)
    out = pd.concat(rows, ignore_index=True)
    return out.dropna(subset=["score", "attack_club", "defence_club"])


def fit_poisson(long: pd.DataFrame, clubs: list[str], weights: np.ndarray,
                cfg: ScoreModelConfig) -> tuple[np.ndarray, bool]:
    """Ridge-regularised Poisson GLM by iteratively reweighted least squares.

    Columns: an intercept, a home term, then one attack and one defence
    coefficient per club. The ridge penalty is applied to the club effects
    only -- the intercept and home term are identified on their own and
    should not be shrunk toward zero.
    """
    n = len(long)
    k = len(clubs)
    index = {club: i for i, club in enumerate(clubs)}

    design = np.zeros((n, 2 + 2 * k))
    design[:, 0] = 1.0
    design[:, 1] = long["is_home"].to_numpy(dtype=float) - 0.5
    rows = np.arange(n)
    design[rows, 2 + long["attack_club"].map(index).to_numpy(dtype=int)] = 1.0
    design[rows, 2 + k + long["defence_club"].map(index).to_numpy(dtype=int)] = 1.0

    y = long["score"].to_numpy(dtype=float)

    penalty = np.eye(2 + 2 * k) * cfg.ridge
    penalty[0, 0] = penalty[1, 1] = 0.0      # do not shrink these

    beta = np.zeros(2 + 2 * k)
    beta[0] = math.log(max(y.mean(), 1.0))
    converged = False

    for _ in range(cfg.max_iter):
        eta = np.clip(design @ beta, -5.0, 6.0)
        mu = np.exp(eta)
        # Poisson IRLS: working response and weights.
        z = eta + (y - mu) / mu
        w = weights * mu
        wx = design * w[:, None]
        try:
            new = np.linalg.solve(design.T @ wx + penalty, wx.T @ z)
        except np.linalg.LinAlgError:
            break
        if np.max(np.abs(new - beta)) < cfg.tolerance:
            beta = new
            converged = True
            break
        beta = new

    return beta, converged


def estimate_alpha(long: pd.DataFrame, mu: np.ndarray,
                   weights: np.ndarray) -> float:
    """Overdispersion, from the Pearson residuals.

    variance = mu + alpha * mu^2, so alpha is the average of
    ((y - mu)^2 - mu) / mu^2. Clipped at zero, where the distribution is
    simply Poisson.
    """
    y = long["score"].to_numpy(dtype=float)
    mu = np.maximum(mu, 1e-6)
    per_obs = ((y - mu) ** 2 - mu) / mu ** 2
    total = weights.sum()
    if total <= 0:
        return 0.0
    return max(0.0, float((per_obs * weights).sum() / total))


class ScoreModel:
    """Fits club parameters once per season, from the seasons before it."""

    def __init__(self, resolver: ClubResolver,
                 config: ScoreModelConfig | None = None):
        self.resolver = resolver
        self.cfg = config or ScoreModelConfig()
        self.fits: dict[int, ScoreFit] = {}

    # -- fitting -----------------------------------------------------------

    def fit_for_season(self, fct_match: pd.DataFrame, season: int,
                       up_to_seq: int | None = None) -> ScoreFit | None:
        """Fit on history before a point in time.

        Always the `window` seasons before `season`; when `up_to_seq` is
        given, also the matches of `season` itself with a lower match_seq,
        so a mid-season refit can see current form. Never the match being
        predicted, nor anything after it.
        """
        cfg = self.cfg
        played = fct_match[fct_match["result_type"].eq("played")]
        history = played[
            played["season"].between(season - cfg.window, season - 1)]

        if up_to_seq is not None:
            current = played[played["season"].eq(season)
                             & (played["match_seq"] < up_to_seq)]
            history = pd.concat([history, current], ignore_index=True)

        if len(history) < cfg.min_window_matches:
            return None

        long = _long_form(history)
        if long.empty:
            return None

        clubs = sorted(set(long["attack_club"]) | set(long["defence_club"]))

        # Exponential decay: a match one half-life back counts half.
        age = season - long["season"].to_numpy(dtype=float)
        weights = 0.5 ** (age / max(cfg.half_life_seasons, 1e-6))

        beta, converged = fit_poisson(long, clubs, weights, cfg)

        k = len(clubs)
        # Centre the club effects so the baseline carries the overall level;
        # the ridge leaves them only loosely identified otherwise.
        attack = beta[2:2 + k]
        defence = beta[2 + k:2 + 2 * k]
        shift = attack.mean() + defence.mean()
        attack = attack - attack.mean()
        defence = defence - defence.mean()

        eta = np.clip(
            beta[0] + shift
            + (long["is_home"].to_numpy(dtype=float) - 0.5) * beta[1]
            + attack[long["attack_club"].map(
                {c: i for i, c in enumerate(clubs)}).to_numpy(dtype=int)]
            + defence[long["defence_club"].map(
                {c: i for i, c in enumerate(clubs)}).to_numpy(dtype=int)],
            -5.0, 6.0)
        alpha = (estimate_alpha(long, np.exp(eta), weights)
                 if cfg.use_negative_binomial else 0.0)

        return ScoreFit(
            season=season,
            shrinkage=cfg.prediction_shrinkage,
            baseline=float(beta[0] + shift),
            home_advantage=float(beta[1]),
            attack={c: float(a) for c, a in zip(clubs, attack)},
            defence={c: float(d) for c, d in zip(clubs, defence)},
            alpha=alpha,
            matches=len(history),
            converged=converged,
        )

    # -- prediction --------------------------------------------------------

    def run(self, fct_match: pd.DataFrame) -> pd.DataFrame:
        """One row per match, with fitted expectations and probabilities.

        Seasons with too little history behind them are skipped rather than
        predicted from a fallback -- a made-up prediction would be scored as
        if it meant something.
        """
        played = fct_match[fct_match["result_type"].eq("played")].copy()
        played = played.sort_values(["season", "match_seq", "match_id"])
        if played.empty:
            return pd.DataFrame()

        rows = []
        for season in sorted(played["season"].unique()):
            season = int(season)
            block = played[played["season"].eq(season)]
            for fit, chunk in self._blocks(fct_match, season, block):
                self.fits[season] = fit        # the last fit of the season
                rows.extend(self._predict(fit, chunk))

        df = pd.DataFrame(rows)
        if not df.empty:
            for col in ("match_id", "season", "match_seq", "margin"):
                df[col] = df[col].astype("Int64")
            for col in ("home_club_id", "away_club_id"):
                df[col] = df[col].astype("string")
        log.info("score model: %s matches predicted across %s seasons",
                 f"{len(df):,}", df["season"].nunique() if not df.empty else 0)
        return df

    def _blocks(self, fct_match: pd.DataFrame, season: int,
                block: pd.DataFrame):
        """Yield (fit, matches) pairs, refitting as the season progresses."""
        cfg = self.cfg
        if (cfg.refit_every_rounds is None
                or "round_number" not in block.columns
                or block["round_number"].isna().all()):
            fit = self.fit_for_season(fct_match, season)
            if fit is not None:
                yield fit, block
            return

        rounds = block["round_number"].fillna(999).astype(int)
        groups = (rounds - 1) // max(cfg.refit_every_rounds, 1)
        for group in sorted(groups.unique()):
            chunk = block[groups.eq(group)]
            if chunk.empty:
                continue
            # Refit on everything before this chunk's first match.
            cutoff = int(chunk["match_seq"].min())
            fit = self.fit_for_season(fct_match, season, up_to_seq=cutoff)
            if fit is None:
                continue
            yield fit, chunk

    def _predict(self, fit: "ScoreFit", block: pd.DataFrame) -> list[dict]:
            rows = []
            for match in block.itertuples(index=False):
                home, away = match.home_club_id, match.away_club_id
                if not home or not away or pd.isna(home) or pd.isna(away):
                    continue
                neutral = bool(getattr(match, "is_neutral_venue", False))
                hm, am = fit.means(home, away, neutral)
                probs = outcome_probabilities(hm, am, fit.alpha)

                rows.append({
                    "match_id": match.match_id,
                    "season": match.season,
                    "match_date": match.match_date,
                    "match_seq": match.match_seq,
                    "home_club_id": home,
                    "away_club_id": away,
                    "is_home": True,
                    "is_finals": bool(match.is_finals),
                    "home_mean": round(hm, 2),
                    "away_mean": round(am, 2),
                    "alpha": round(fit.alpha, 4),
                    "win_probability": probs["p_home_win_or_half_draw"],
                    "expected_margin": round(
                        probs["expected_home_score"]
                        - probs["expected_away_score"], 2),
                    "margin": match.margin,
                    **probs,
                })
            return rows

    # -- inspection --------------------------------------------------------

    def fit_table(self) -> pd.DataFrame:
        """The fitted parameters per season, for inspection and charting."""
        rows = []
        for season, fit in sorted(self.fits.items()):
            rows.append({
                "season": season,
                "baseline_points": round(math.exp(fit.baseline), 2),
                "home_advantage_log": round(fit.home_advantage, 4),
                "home_advantage_pct": round(
                    100 * (math.exp(fit.home_advantage) - 1), 1),
                "alpha": round(fit.alpha, 4),
                "shrinkage": fit.shrinkage,
                "clubs": len(fit.attack),
                "window_matches": fit.matches,
                "converged": fit.converged,
            })
        return pd.DataFrame(rows)

    def club_table(self) -> pd.DataFrame:
        """Fitted attack and defence per club per season.

        Multiplicative, so the readable form is a percentage: an attack of
        +15% means a club scores 15% more than the league baseline against
        an average defence.
        """
        rows = []
        for season, fit in sorted(self.fits.items()):
            for club in fit.attack:
                rows.append({
                    "season": season,
                    "club_id": club,
                    "attack_log": round(fit.attack[club], 4),
                    "defence_log": round(fit.defence[club], 4),
                    "attack_pct": round(
                        100 * (math.exp(fit.attack[club]) - 1), 1),
                    # A negative defence coefficient means opponents score
                    # less, so flip the sign to make "higher is better".
                    "defence_pct": round(
                        100 * (1 - math.exp(fit.defence[club])), 1),
                })
        df = pd.DataFrame(rows)
        if not df.empty:
            df["club_id"] = df["club_id"].astype("string")
            df["season"] = df["season"].astype("Int64")
        return df
