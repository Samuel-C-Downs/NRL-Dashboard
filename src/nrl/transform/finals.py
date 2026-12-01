"""Finals stages, and working out which matches were played on neutral ground.

Two jobs, both of which need the curated reference tables rather than
inference alone.

**Normalising round labels.** The source uses about 22 different finals
labels across five competition eras, and they are not consistent: "Semi
Final" and "Semi Finals" are the same stage, "Grand Final Rep." is a replay
of a drawn grand final, and the McIntyre-era "Minor Prelim Semi" has no
modern equivalent. Without a mapping there is no way to ask how many grand
finals a club has played.

Chronological order is NOT this module's job -- `match_seq` in the mart
already orders matches within a season by date, which is the true sequence.
`stage_order` here is for grouping and display, so a dashboard can show a
finals series as a progression rather than as a list of era-specific names.

**Neutral venues.** Home advantage does not apply when nobody is at home,
and grand finals are played at a venue set by the competition rather than
earned. Leaving those matches with a home-ground bonus overstates the
favourite and, worse, feeds back into the rolling home-advantage estimate.

A club's home grounds are derived rather than listed: whichever venues it
played at least `min_home_matches` home matches at in that season. That
handles secondary home grounds, relocations and clubs that moved mid-era
without anyone maintaining a list. A venue that is not a home ground of the
home club counts as neutral, as does any grand final.
"""

from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..config import REFERENCE_DIR

log = logging.getLogger(__name__)

# "Round 1", and themed rounds such as "Round 10 - Magic Round" or
# "Round 7 - ANZAC Round", which are ordinary rounds with a name attached.
# The suffix must follow a dash: a label like "Round 28 Qualifying Final"
# should NOT quietly pass as regular season, it should fail the gate.
_ROUND = re.compile(r"^round\s+\d+(\s*[-\u2013]\s*.+)?$", re.IGNORECASE)

# The part after the dash: "Magic Round", "Indigenous Round". Worth keeping
# -- Magic Round puts every match at one venue, which is why those show up
# as neutral.
_ROUND_THEME = re.compile(r"^round\s+\d+\s*[-\u2013]\s*(.+)$", re.IGNORECASE)

REGULAR_SEASON = "regular"

# How many home matches at a venue before it counts as a club's home ground
# for that season. One is too few: a single promotional fixture in Perth or
# a grand final is not a home ground.
MIN_HOME_MATCHES = 2


class UnknownRoundLabel(KeyError):
    """A label with no mapping. Never guessed at: an unmapped finals label
    would silently become 'regular season' and corrupt every finals count."""


@dataclass(frozen=True)
class FinalsStage:
    label: str
    stage: str
    stage_order: int
    is_decider: bool
    confidence: str = "certain"
    note: str = ""


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"reference table missing: {path}")
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


class FinalsClassifier:
    """Round label -> finals stage, from reference/round_labels.csv."""

    def __init__(self, stages: dict[str, FinalsStage]):
        self.stages = stages

    @classmethod
    def load(cls, ref_dir: Path | None = None) -> "FinalsClassifier":
        ref_dir = ref_dir or REFERENCE_DIR
        stages = {}
        for row in _read_csv(ref_dir / "round_labels.csv"):
            stages[row["label"]] = FinalsStage(
                label=row["label"],
                stage=row["stage"],
                stage_order=int(row["stage_order"]),
                is_decider=row.get("is_decider", "").strip().lower() == "yes",
                confidence=row.get("confidence", "certain"),
                note=row.get("note", ""),
            )
        return cls(stages)

    # -- classification ----------------------------------------------------

    def is_regular_season(self, label: str | None) -> bool:
        return bool(label) and bool(_ROUND.match(label.strip()))

    @staticmethod
    def theme_of(label: str | None) -> str | None:
        """'Round 10 - Magic Round' -> 'Magic Round'; None if unthemed."""
        if not label:
            return None
        m = _ROUND_THEME.match(label.strip())
        return m.group(1).strip() if m else None

    def stage_of(self, label: str | None) -> FinalsStage | None:
        """None for the regular season; raises for an unmapped finals label."""
        if not label:
            return None
        label = label.strip()
        if self.is_regular_season(label):
            return None
        try:
            return self.stages[label]
        except KeyError:
            raise UnknownRoundLabel(
                f"no mapping for round label {label!r} -- add it to "
                f"round_labels.csv rather than letting it be counted as a "
                f"regular-season match"
            ) from None

    def unmapped(self, labels) -> list[str]:
        """Finals labels with no mapping. Used by the validation gate and by
        the mart builder before it writes anything."""
        missing = set()
        for label in labels:
            if not label or self.is_regular_season(label):
                continue
            if label.strip() not in self.stages:
                missing.add(label.strip())
        return sorted(missing)

    def annotate(self, fct_match: pd.DataFrame) -> pd.DataFrame:
        """Add finals_stage, finals_stage_order and is_decider.

        Only premiership matches are classified. The 1997 World Club
        Challenge has its own round labels, and treating them as premiership
        finals would put English clubs in the grand final counts.
        """
        out = fct_match.copy()
        premiership = out["match_type"].eq("premiership")

        unmapped = self.unmapped(out.loc[premiership, "round_label"].dropna())
        if unmapped:
            raise UnknownRoundLabel(
                f"{len(unmapped)} unmapped finals label(s); refusing to "
                f"annotate: {unmapped}"
            )

        def stage_field(label, field, default):
            stage = self.stage_of(label) if label else None
            return getattr(stage, field) if stage else default

        labels = out["round_label"].where(premiership)
        out["finals_stage"] = [
            stage_field(v, "stage", REGULAR_SEASON) if pd.notna(v) else None
            for v in labels
        ]
        out["finals_stage_order"] = [
            stage_field(v, "stage_order", -1) if pd.notna(v) else None
            for v in labels
        ]
        out["is_decider"] = [
            stage_field(v, "is_decider", False) if pd.notna(v) else False
            for v in labels
        ]

        out["round_theme"] = [
            self.theme_of(v) if pd.notna(v) else None
            for v in out["round_label"]
        ]
        out["round_theme"] = out["round_theme"].astype("string")

        out["finals_stage"] = out["finals_stage"].astype("string")
        out["finals_stage_order"] = out["finals_stage_order"].astype("Int64")
        out["is_decider"] = out["is_decider"].fillna(False).astype(bool)
        return out


# ---------------------------------------------------------------------------
# Neutral venues
# ---------------------------------------------------------------------------


def home_grounds(fct_match: pd.DataFrame,
                 min_home_matches: int = MIN_HOME_MATCHES
                 ) -> set[tuple[int, str, int]]:
    """(season, club_id, venue_id) triples where a club was genuinely at home.

    Derived from how often a club actually hosted there, rather than from a
    maintained list of home grounds -- which nobody has for 1908, and which
    would miss relocations, shared tenancies and secondary grounds.
    """
    played = fct_match[fct_match["venue_id"].notna()
                       & fct_match["home_club_id"].notna()]
    counts = (played.groupby(["season", "home_club_id", "venue_id"])
              .size().reset_index(name="n"))
    counts = counts[counts["n"] >= min_home_matches]
    return {(int(r.season), str(r.home_club_id), int(r.venue_id))
            for r in counts.itertuples(index=False)}


def mark_neutral_venues(fct_match: pd.DataFrame,
                        min_home_matches: int = MIN_HOME_MATCHES
                        ) -> pd.DataFrame:
    """Add `is_neutral_venue` and `home_club_at_home`.

    A match is neutral when the venue is not one of the home club's home
    grounds that season, or when it is a grand final -- those are played at a
    venue the competition chooses, so neither side is hosting even if one of
    them happens to play there during the year.
    """
    out = fct_match.copy()
    grounds = home_grounds(out, min_home_matches)

    at_home = [
        bool(pd.notna(season) and pd.notna(club) and pd.notna(venue)
             and (int(season), str(club), int(venue)) in grounds)
        for season, club, venue in zip(out["season"], out["home_club_id"],
                                       out["venue_id"])
    ]
    out["home_club_at_home"] = at_home

    # Both are championship deciders played at a designated ground rather
    # than a home ground, so neither is treated as a home match. 12 challenge
    # matches, immaterial to the ratings either way -- the point is that the
    # two stages are the same kind of event.
    is_grand_final = (out["finals_stage"].isin(("grand_final",
                                                "challenge_final"))
                      if "finals_stage" in out.columns
                      else pd.Series(False, index=out.index))

    out["is_neutral_venue"] = (~pd.Series(at_home, index=out.index)
                               | is_grand_final.fillna(False))
    return out


def neutral_venue_summary(fct_match: pd.DataFrame) -> pd.DataFrame:
    """How many matches per season were played on neutral ground.

    Worth looking at before trusting the flag: a sudden spike means either a
    real scheduling change (Magic Round, the Las Vegas opening) or that a
    club's home ground was not detected.
    """
    if "is_neutral_venue" not in fct_match.columns:
        raise ValueError("call mark_neutral_venues first")

    played = fct_match[fct_match["match_type"].eq("premiership")]
    out = played.groupby("season").agg(
        matches=("match_id", "size"),
        neutral=("is_neutral_venue", "sum"),
    ).reset_index()
    out["neutral_pct"] = (100 * out["neutral"] / out["matches"]).round(1)
    for col in ("season", "matches", "neutral"):
        out[col] = out[col].astype("Int64")
    return out
