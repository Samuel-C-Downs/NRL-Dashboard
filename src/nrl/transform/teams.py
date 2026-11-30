"""Resolve season-scoped team slugs to stable clubs.

Rugby League Project slugs are scoped to a season, so one club can appear
under several over its history -- Canterbury-Bankstown under six, the
Roosters under four. Attributing matches to the slug would scatter a single
club across the leaderboard.

This module turns a slug into a `club_id` using the curated reference
tables, and optionally rolls a club up to whichever modern club inherits
its history.

The two questions it answers are genuinely different:

    "Who played this match?"      -> club_id, always the club of the day
    "Whose record does it join?"  -> heritage_id, which follows inheritance

Both are exposed, because the dashboard wants both: a 1994 match was played
by St George, but a Dragons all-time total should include it. Wests Tigers
inherits nothing, so Balmain's record stays Balmain's.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from ..config import REFERENCE_DIR


class UnknownSlug(KeyError):
    """A slug with no mapping. Never guessed at -- it means the reference
    tables are behind the data, which the validation gate should catch
    before anything is published."""


@dataclass(frozen=True)
class Club:
    club_id: str
    club_name: str
    short_name: str
    status: str                 # active | defunct | merged
    lineage_note: str = ""


@dataclass(frozen=True)
class LineageEdge:
    from_club_id: str
    to_club_id: str
    year: int
    relation: str               # merged_into | participated_in | name_reused | ...
    inherits_history: bool
    note: str = ""


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"reference table missing: {path}")
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


class ClubResolver:
    """Slug -> club -> heritage club, built from the reference tables."""

    def __init__(
        self,
        clubs: dict[str, Club],
        slug_map: dict[str, str],
        lineage: list[LineageEdge],
    ):
        self.clubs = clubs
        self.slug_map = slug_map
        self.lineage = lineage

        # Only inheriting edges can move a club's record. The validation
        # gate guarantees this graph is acyclic, so the walk below ends.
        self._inherits_to: dict[str, str] = {
            e.from_club_id: e.to_club_id for e in lineage if e.inherits_history
        }
        self._heritage_cache: dict[str, str] = {}

    # -- construction ------------------------------------------------------

    @classmethod
    def load(cls, ref_dir: Path | None = None) -> "ClubResolver":
        ref_dir = ref_dir or REFERENCE_DIR

        clubs = {
            r["club_id"]: Club(
                club_id=r["club_id"],
                club_name=r["club_name"],
                short_name=r["short_name"],
                status=r["status"],
                lineage_note=r.get("lineage_note", ""),
            )
            for r in _read_csv(ref_dir / "clubs.csv")
        }

        slug_map = {r["slug"]: r["club_id"]
                    for r in _read_csv(ref_dir / "team_slug_map.csv")}

        lineage = [
            LineageEdge(
                from_club_id=r["from_club_id"],
                to_club_id=r["to_club_id"],
                year=int(r["year"]),
                relation=r["relation"],
                inherits_history=r.get("inherits_history", "").strip().lower() == "yes",
                note=r.get("note", ""),
            )
            for r in _read_csv(ref_dir / "club_lineage.csv")
        ]

        return cls(clubs, slug_map, lineage)

    # -- resolution --------------------------------------------------------

    def club_id(self, slug: str) -> str:
        """The club that actually played, as it was known at the time."""
        try:
            return self.slug_map[slug]
        except KeyError:
            raise UnknownSlug(
                f"no club mapping for slug '{slug}' -- add it to "
                f"team_slug_map.csv rather than letting the match be dropped"
            ) from None

    def club(self, slug: str) -> Club:
        return self.clubs[self.club_id(slug)]

    def heritage_id(self, club_id: str) -> str:
        """The club whose all-time record this club's matches belong to.

        Follows inheriting lineage edges to the end of the chain. A club
        nothing inherits from returns itself.
        """
        if club_id in self._heritage_cache:
            return self._heritage_cache[club_id]

        seen = [club_id]
        current = club_id
        while current in self._inherits_to:
            current = self._inherits_to[current]
            if current in seen:            # guarded by the acyclic check
                break
            seen.append(current)

        # Cache every club on the chain; they all land in the same place.
        for node in seen:
            self._heritage_cache[node] = current
        return current

    def resolve(self, slug: str, roll_up: bool = False) -> str:
        """club_id for the slug, or its heritage club when `roll_up`."""
        resolved = self.club_id(slug)
        return self.heritage_id(resolved) if roll_up else resolved

    def predecessors(self, club_id: str) -> set[str]:
        """Clubs whose records roll into this one (not including itself)."""
        return {c for c in self.clubs
                if c != club_id and self.heritage_id(c) == club_id}

    # -- introspection -----------------------------------------------------

    def slugs_for(self, club_id: str) -> list[str]:
        return sorted(s for s, c in self.slug_map.items() if c == club_id)

    def unmapped(self, slugs) -> list[str]:
        """Which of these slugs have no mapping. Used by the validation gate
        and by the mart builder before it starts writing."""
        return sorted({s for s in slugs if s and s not in self.slug_map})

    def summary(self) -> dict:
        inheriting = {e.from_club_id for e in self.lineage if e.inherits_history}
        return {
            "clubs": len(self.clubs),
            "slugs": len(self.slug_map),
            "lineage_edges": len(self.lineage),
            "inheriting_edges": len(inheriting),
            "active_clubs": sum(1 for c in self.clubs.values()
                                if c.status == "active"),
            "multi_slug_clubs": sum(
                1 for c in self.clubs if len(self.slugs_for(c)) > 1),
        }
