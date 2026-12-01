"""The honour roll: who actually won each premiership.

This is not the same question as who won the grand final, and conflating
them gets three things wrong.

**Melbourne.** They won the 2007 and 2009 grand finals on the field and were
stripped in 2010 for salary cap breaches. The match result is a fact and the
source records it; the premiership is a separate fact and is not theirs. A
leaderboard built on `winner_club_id` credits them with six.

**The early decades.** Several seasons had no finals at all -- the club that
finished top of the ladder was the premier, full stop. Others were decided
by a match labelled "Final" rather than "Grand Final".

**1997.** Two parallel premierships, the ARL's and Super League's, so that
year has two premiers rather than one.

So the roll is DERIVED where the data supports it and OVERRIDDEN where it
does not. The derivation covers 119 seasons; the override file holds the
handful of exceptions, with a confidence column, so the decisions are
visible in a diff rather than buried in code.

Also produced here, because the dashboard wants to mark all three and they
are genuinely different states:

    premier         won the decider (or topped the ladder, pre-finals)
    minor_premier   finished first on the regular-season ladder
    finalist        reached the finals series
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..config import REFERENCE_DIR

log = logging.getLogger(__name__)

# Stages that can decide a premiership, in order of authority. A grand final
# outranks a bare "Final", which outranks finishing top of the ladder.
# A challenge was played after the final and settled the title, so it
# outranks it. 1930: St George won the final and Western Suburbs, the minor
# premier, won the challenge 27-2 and the premiership with it.
DECIDING_STAGES = ("challenge_final", "grand_final", "final")


@dataclass(frozen=True)
class PremiershipOverride:
    season_slug: str
    premier_club_id: str | None
    status: str          # stripped | corrected | awarded
    confidence: str
    note: str


def load_overrides(ref_dir: Path | None = None
                   ) -> dict[str, PremiershipOverride]:
    path = (ref_dir or REFERENCE_DIR) / "premiership_overrides.csv"
    if not path.exists():
        log.warning("no premiership overrides at %s; deriving everything", path)
        return {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {
        r["season_slug"]: PremiershipOverride(
            season_slug=r["season_slug"],
            premier_club_id=(r["premier_club_id"] or None),
            status=r.get("status", "corrected"),
            confidence=r.get("confidence", "certain"),
            note=r.get("note", ""),
        )
        for r in rows
    }


def regular_season_ladder(team_match: pd.DataFrame, season_slug: str,
                          points_per_win: int = 2,
                          points_per_draw: int = 1) -> pd.DataFrame:
    """The ladder a season finished on, finals excluded.

    Computed rather than read from a column, because competition points have
    not always been 2-1-0. The order is points, then differential, then
    points scored -- the modern tiebreak, applied throughout for
    comparability, which is a simplification for the early decades.
    """
    block = team_match[
        team_match["season_slug"].eq(season_slug)
        & team_match["match_type"].eq("premiership")
        & team_match["result_type"].eq("played")
        & ~team_match["is_finals"].fillna(False)
    ]
    if block.empty:
        return pd.DataFrame()

    ladder = block.groupby("club_id").agg(
        played=("result", "size"),
        wins=("result", lambda s: (s == "W").sum()),
        draws=("result", lambda s: (s == "D").sum()),
        losses=("result", lambda s: (s == "L").sum()),
        points_for=("points_for", "sum"),
        points_against=("points_against", "sum"),
    ).reset_index()
    ladder["differential"] = ladder["points_for"] - ladder["points_against"]
    ladder["competition_points"] = (ladder["wins"] * points_per_win
                                    + ladder["draws"] * points_per_draw)
    return ladder.sort_values(
        ["competition_points", "differential", "points_for"],
        ascending=False).reset_index(drop=True)


def _decider(fct_match: pd.DataFrame, season_slug: str) -> pd.Series | None:
    """The match that decided a season, or None if there was no finals series.

    A drawn grand final was replayed, so there can be two; the later one is
    the decider.
    """
    block = fct_match[
        fct_match["season_slug"].eq(season_slug)
        & fct_match["match_type"].eq("premiership")
        & fct_match["result_type"].eq("played")
    ]
    for stage in DECIDING_STAGES:
        candidates = block[block["finals_stage"].eq(stage)]
        if not candidates.empty:
            return candidates.sort_values("match_seq").iloc[-1]
    return None


def build_premierships(fct_match: pd.DataFrame, team_match: pd.DataFrame,
                       season_refs: dict,
                       ref_dir: Path | None = None) -> pd.DataFrame:
    """One row per season: premier, minor premier, and how it was decided."""
    overrides = load_overrides(ref_dir)
    rows = []

    for slug, ref in sorted(season_refs.items(), key=lambda kv: kv[1].year):
        ladder = regular_season_ladder(team_match, slug)
        minor_premier = ladder.iloc[0]["club_id"] if not ladder.empty else None

        decider = _decider(fct_match, slug)

        # A season with no played matches at all is a fixture list, not a
        # competition. Without this it falls through to the minor-premiership
        # branch and reports a season decided on a ladder that is empty.
        if ladder.empty and decider is None:
            rows.append({
                "season_slug": slug, "season": ref.year, "era": ref.prefix,
                "premier_club_id": None, "derived_premier_club_id": None,
                "minor_premier_club_id": None, "decided_by": "not_played",
                "decider_match_id": None, "status": "not_played",
                "confidence": "derived", "finalists": "", "finalist_count": 0,
                "note": "no completed matches",
            })
            continue

        if decider is not None:
            derived = decider["winner_club_id"]
            decided_by = decider["finals_stage"]
            decider_id = int(decider["match_id"])
            # A drawn decider awards nothing, so authority falls back to the
            # ladder -- which is what happened in 1910: Newtown and South
            # Sydney drew the final 4-4, there was no replay, and Newtown
            # took the title as minor premier. `_decider` already returns the
            # last deciding match, so a replayed final never reaches here.
            if pd.isna(derived):
                derived = minor_premier
                decided_by = "minor_premiership_after_draw"
        else:
            # No finals: the minor premier was the premier.
            derived = minor_premier
            decided_by = "minor_premiership"
            decider_id = None

        override = overrides.get(slug)
        premier = override.premier_club_id if override else derived
        status = override.status if override else "awarded"
        note = override.note if override else ""
        confidence = override.confidence if override else "derived"

        finalists = fct_match[
            fct_match["season_slug"].eq(slug)
            & fct_match["is_finals"].fillna(False)
            & fct_match["match_type"].eq("premiership")
        ]
        finalist_ids = sorted(
            set(finalists["home_club_id"].dropna())
            | set(finalists["away_club_id"].dropna()))

        rows.append({
            "season_slug": slug,
            "season": ref.year,
            "era": ref.prefix,
            "premier_club_id": premier,
            "derived_premier_club_id": derived,
            "minor_premier_club_id": minor_premier,
            "decided_by": decided_by,
            "decider_match_id": decider_id,
            "status": status,
            "confidence": confidence,
            "finalists": "|".join(finalist_ids),
            "finalist_count": len(finalist_ids),
            "note": note,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["season"] = df["season"].astype("Int64")
    df["decider_match_id"] = df["decider_match_id"].astype("Int64")
    df["finalist_count"] = df["finalist_count"].astype("Int64")
    for col in ("premier_club_id", "derived_premier_club_id",
                "minor_premier_club_id", "season_slug", "era", "decided_by",
                "status", "confidence", "finalists", "note"):
        df[col] = df[col].astype("string")

    # A premier who did not top the ladder: the interesting case, and the
    # reason both are worth marking separately.
    df["premier_was_minor_premier"] = (
        df["premier_club_id"].notna()
        & df["premier_club_id"].eq(df["minor_premier_club_id"]))
    return df


def honour_roll(premierships: pd.DataFrame, clubs: dict) -> pd.DataFrame:
    """Premierships per club, counting only titles actually held.

    `grand_finals_won` is the on-field count and will exceed `premierships`
    wherever a title was stripped -- which is the distinction the whole
    module exists to preserve.
    """
    if premierships.empty:
        return premierships

    held = premierships[premierships["premier_club_id"].notna()]
    on_field = premierships[premierships["derived_premier_club_id"].notna()]
    minor = premierships[premierships["minor_premier_club_id"].notna()]

    # Every club with a claim of any kind, so a club whose titles were all
    # stripped still appears -- showing 0 premierships against 2 grand
    # finals won is the whole point of keeping the two apart.
    candidates = sorted(
        set(held["premier_club_id"])
        | set(on_field["derived_premier_club_id"])
        | set(minor["minor_premier_club_id"]))
    out = pd.DataFrame({"club_id": candidates})

    counts = held.groupby("premier_club_id")
    out["premierships"] = out["club_id"].map(counts.size()).fillna(0).astype(int)
    out["first"] = out["club_id"].map(counts["season"].min()).astype("Int64")
    out["last"] = out["club_id"].map(counts["season"].max()).astype("Int64")
    out["seasons"] = out["club_id"].map(
        counts["season"].apply(
            lambda s: "|".join(str(int(v)) for v in sorted(s)))).fillna("")

    out["grand_finals_won"] = out["club_id"].map(
        on_field.groupby("derived_premier_club_id").size()).fillna(0).astype(int)
    out["minor_premierships"] = out["club_id"].map(
        minor.groupby("minor_premier_club_id").size()).fillna(0).astype(int)

    # Titles won on the field but not held. Non-zero only where something
    # was stripped.
    out["titles_stripped"] = (out["grand_finals_won"]
                              - out["premierships"]).clip(lower=0)

    out["club_name"] = out["club_id"].map(
        lambda c: clubs[c].club_name if c in clubs else c)
    return out.sort_values(
        ["premierships", "grand_finals_won"], ascending=False
    ).reset_index(drop=True)
