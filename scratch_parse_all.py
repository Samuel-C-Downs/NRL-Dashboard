"""Scratch: parse every discovered season and inventory what comes back.

Run from the project root with the venv active:

    python scratch_parse_all.py              # all seasons in the manifest
    python scratch_parse_all.py --from 1990  # just a slice, while iterating

Reads reference/seasons.json, fetches each season's results page (cached, so
only the first run is slow -- roughly four minutes for 121 seasons), parses
it, and reports:

  * per-era match counts and data completeness
  * every team slug ever seen, with the years and display names it appeared under
  * the round-label vocabulary across eras
  * any season that looks wrong enough to investigate

Two artifacts land in reference/ as a starting point for the mapping work:
team_slugs_observed.csv and round_labels_observed.csv. Both are inventories of
what the source actually contains -- not decisions. The decisions go in
team_mappings.csv, by hand.
"""

from __future__ import annotations

import argparse
import csv
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from nrl.config import REFERENCE_DIR
from nrl.fetch import RLPClient, load_manifest
from nrl.parse import parse_season_results

logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")
log = logging.getLogger("parse_all")
log.setLevel(logging.INFO)


@dataclass
class SlugRecord:
    """Everything observed about one season-scoped team slug."""

    slug: str
    first_year: int
    last_year: int
    matches: int = 0
    names: Counter = field(default_factory=Counter)
    prefixes: set = field(default_factory=set)
    types: Counter = field(default_factory=Counter)

    @property
    def is_premiership(self) -> bool:
        """True if this slug ever played a premiership match.

        False means the club only appears in exhibition fixtures -- the
        English sides in the 1997 World Club Challenge -- and so does not
        belong in the premiership mapping table.
        """
        return self.types.get("premiership", 0) > 0


def summarise(label: str, rows: list[tuple]) -> None:
    print(f"\n--- {label} ---")
    if not rows:
        print("  (none)")
        return
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  " + "  ".join(str(c).ljust(w) for c, w in zip(row, widths)).rstrip())


def main() -> None:
    client = RLPClient()
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="year_from", type=int, default=None)
    ap.add_argument("--to", dest="year_to", type=int, default=None)
    args = ap.parse_args()

    seasons = load_manifest()
    refs = sorted(seasons.values(), key=lambda s: (s.year, s.slug))
    if args.year_from:
        refs = [r for r in refs if r.year >= args.year_from]
    if args.year_to:
        refs = [r for r in refs if r.year <= args.year_to]

    print(f"parsing {len(refs)} seasons ({refs[0].year}-{refs[-1].year})\n")

    all_matches = 0
    per_season: dict[str, dict] = {}
    slugs: dict[str, SlugRecord] = {}
    round_labels: dict[str, Counter] = defaultdict(Counter)
    competitions: Counter = Counter()
    failures: list[tuple[str, str]] = []

    for i, ref in enumerate(refs, 1):
        try:
            result = client.get(ref.results_path, season=ref.year)
            matches = parse_season_results(result.text, ref.year, ref.slug)
        except Exception as exc:
            failures.append((ref.slug, f"{type(exc).__name__}: {exc}"))
            continue

        all_matches += len(matches)
        per_season[ref.slug] = {
            "year": ref.year,
            "prefix": ref.prefix,
            "matches": len(matches),
            "no_date": sum(m.match_date is None for m in matches),
            "no_score": sum(m.home_score is None or m.away_score is None
                            for m in matches),
            "no_venue": sum(m.venue_id is None for m in matches),
            "no_crowd": sum(m.attendance is None for m in matches),
            "no_round": sum(m.round_label is None for m in matches),
            "dupes": len(matches) - len({m.match_id for m in matches}),
            "non_prem": sum(m.match_type != "premiership" for m in matches),
            "teams": len({m.home_team_slug for m in matches}
                         | {m.away_team_slug for m in matches} - {None}),
        }

        for m in matches:
            if m.round_label:
                round_labels[ref.prefix][m.round_label] += 1
            if m.competition_name:
                competitions[m.competition_name] += 1
            for slug, name in ((m.home_team_slug, m.home_team),
                               (m.away_team_slug, m.away_team)):
                if not slug:
                    continue
                rec = slugs.get(slug)
                if rec is None:
                    rec = slugs[slug] = SlugRecord(slug, ref.year, ref.year)
                rec.first_year = min(rec.first_year, ref.year)
                rec.last_year = max(rec.last_year, ref.year)
                rec.matches += 1
                rec.prefixes.add(ref.prefix)
                rec.types[m.match_type] += 1
                if name:
                    rec.names[name] += 1

        if i % 20 == 0:
            log.info("%s/%s seasons (%s matches so far)", i, len(refs), all_matches)

    # ---------------------------------------------------------------- report

    print(f"\n{'=' * 72}")
    print(f"{len(per_season)} seasons parsed, {all_matches:,} matches, "
          f"{len(slugs)} distinct team slugs")
    print("=" * 72)

    by_era: dict[str, dict] = defaultdict(lambda: defaultdict(int))
    for info in per_season.values():
        era = by_era[info["prefix"]]
        era["seasons"] += 1
        for key in ("matches", "no_date", "no_score", "no_venue",
                    "no_crowd", "no_round", "dupes"):
            era[key] += info[key]

    summarise(
        "completeness by era (counts of MISSING values)",
        [("era", "seasons", "matches", "no_date", "no_score", "no_venue",
          "no_crowd", "no_round", "dupes")]
        + [(era, d["seasons"], f"{d['matches']:,}", d["no_date"], d["no_score"],
            d["no_venue"], d["no_crowd"], d["no_round"], d["dupes"])
           for era, d in sorted(by_era.items(),
                                key=lambda kv: min(
                                    i["year"] for i in per_season.values()
                                    if i["prefix"] == kv[0]))],
    )

    # Seasons worth a look: missing dates or scores, or duplicate IDs.
    suspect = [(slug, i["year"], i["matches"], i["no_date"], i["no_score"], i["dupes"])
               for slug, i in per_season.items()
               if i["no_date"] or i["no_score"] or i["dupes"]]
    summarise(
        "seasons with missing dates/scores or duplicate ids",
        [("slug", "year", "matches", "no_date", "no_score", "dupes")]
        + sorted(suspect, key=lambda r: r[1]),
    )

    type_counts = Counter()
    for info in per_season.values():
        type_counts["non_premiership"] += info["non_prem"]
    non_prem_slugs = [r for r in slugs.values() if not r.is_premiership]
    print(f"\n--- match types ---")
    print(f"  premiership        : {all_matches - type_counts['non_premiership']:,}")
    print(f"  non-premiership    : {type_counts['non_premiership']:,}")
    print(f"  slugs that NEVER play a premiership match: {len(non_prem_slugs)}")
    for r in sorted(non_prem_slugs, key=lambda r: r.slug):
        print(f"      {r.slug:<34} {r.matches:>3} matches  "
              f"[{', '.join(n for n, _ in r.names.most_common(1))}]")

    summarise(
        "round labels that carry no round number, by era",
        [("era", "label", "matches")]
        + [(era, label, n)
           for era, counter in round_labels.items()
           for label, n in counter.most_common()
           if not label.lower().startswith("round")],
    )

    print(f"\n--- competitions appearing in results pages ({len(competitions)}) ---")
    for name, n in competitions.most_common(15):
        print(f"  {n:>6}  {name}")
    if len(competitions) > 15:
        print(f"  ... and {len(competitions) - 15} more")

    if failures:
        summarise("FAILURES", [("slug", "error")] + failures)

    # ------------------------------------------------------------- artifacts

    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)

    slug_path = REFERENCE_DIR / "team_slugs_observed.csv"
    with slug_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["slug", "first_year", "last_year", "seasons_span",
                    "matches", "eras", "premiership_matches", "names_observed"])
        for rec in sorted((r for r in slugs.values() if r.is_premiership),
                          key=lambda r: (r.first_year, r.slug)):
            w.writerow([
                rec.slug, rec.first_year, rec.last_year,
                rec.last_year - rec.first_year + 1,
                rec.matches,
                "|".join(sorted(rec.prefixes)),
                rec.types.get("premiership", 0),
                "|".join(f"{n}({c})" for n, c in rec.names.most_common()),
            ])

    # Clubs that only ever appear in exhibition fixtures, kept separate so
    # they never reach the premiership mapping table.
    nonprem_path = REFERENCE_DIR / "non_premiership_slugs_observed.csv"
    with nonprem_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["slug", "first_year", "last_year", "matches",
                    "match_types", "names_observed"])
        for rec in sorted(non_prem_slugs, key=lambda r: r.slug):
            w.writerow([rec.slug, rec.first_year, rec.last_year, rec.matches,
                        "|".join(f"{t}({c})" for t, c in rec.types.most_common()),
                        "|".join(f"{n}({c})" for n, c in rec.names.most_common())])

    label_path = REFERENCE_DIR / "round_labels_observed.csv"
    with label_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["era", "label", "matches"])
        for era, counter in sorted(round_labels.items()):
            for label, n in counter.most_common():
                w.writerow([era, label, n])

    print(f"\nwrote {slug_path}")
    print(f"wrote {nonprem_path}")
    print(f"wrote {label_path}")

    print("\n--- longest-running premiership slugs ---")
    for rec in sorted((r for r in slugs.values() if r.is_premiership),
                      key=lambda r: -r.matches)[:12]:
        names = ", ".join(n for n, _ in rec.names.most_common(3))
        print(f"  {rec.slug:<34} {rec.first_year}-{rec.last_year}  "
              f"{rec.matches:>5} matches  [{names}]")


if __name__ == "__main__":
    main()
