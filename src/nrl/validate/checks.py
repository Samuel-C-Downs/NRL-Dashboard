"""The gate between building the data and publishing it.

Scrapers fail silently. A site changes its markup, the parser finds nothing,
and the pipeline cheerfully overwrites good Parquet with empty tables. These
checks exist so that fails loudly instead.

Each check returns a `CheckResult`. `run_checks` collects them and
`exit_code` turns the worst severity into a process exit status, so a
scheduled job stops before `publish` and leaves the last good artifact live.

Severities:
    ERROR   -- do not publish
    WARNING -- publish, but someone should look
    INFO    -- recorded for the run log
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path

from ..config import REFERENCE_DIR


class Severity(IntEnum):
    INFO = 0
    WARNING = 1
    ERROR = 2


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: Severity
    message: str
    details: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        mark = "PASS" if self.passed else self.severity.name
        out = f"[{mark:<7}] {self.name}: {self.message}"
        for line in self.details[:20]:
            out += f"\n              {line}"
        if len(self.details) > 20:
            out += f"\n              ... and {len(self.details) - 20} more"
        return out


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------------------
# Reference table integrity
# ---------------------------------------------------------------------------


def check_every_slug_is_mapped(ref_dir: Path = REFERENCE_DIR) -> CheckResult:
    """Every premiership slug the scrape found must resolve to a club.

    An unmapped slug means matches silently vanish from every club-level
    view -- the most damaging kind of failure, because the numbers still
    look plausible.
    """
    observed = _read_csv(ref_dir / "team_slugs_observed.csv")
    mapped = {r["slug"] for r in _read_csv(ref_dir / "team_slug_map.csv")}

    if not observed:
        return CheckResult(
            "every_slug_is_mapped", False, Severity.WARNING,
            "team_slugs_observed.csv is missing or empty -- run the parse first",
        )

    missing = sorted({r["slug"] for r in observed} - mapped)
    return CheckResult(
        "every_slug_is_mapped",
        not missing,
        Severity.ERROR,
        f"{len(missing)} observed slug(s) have no club mapping"
        if missing else f"all {len(observed)} observed slugs are mapped",
        [f"{s}  (seen {next(r['first_year'] for r in observed if r['slug'] == s)}"
         f"-{next(r['last_year'] for r in observed if r['slug'] == s)}, "
         f"{next(r['matches'] for r in observed if r['slug'] == s)} matches)"
         for s in missing],
    )


def check_mapped_slugs_exist(ref_dir: Path = REFERENCE_DIR) -> CheckResult:
    """Mapped slugs that the scrape never saw.

    Only a warning: a typo looks the same as a slug that has legitimately
    stopped appearing, and the latter is harmless.
    """
    observed = {r["slug"] for r in _read_csv(ref_dir / "team_slugs_observed.csv")}
    non_prem = {r["slug"] for r in
                _read_csv(ref_dir / "non_premiership_slugs_observed.csv")}
    mapped = {r["slug"] for r in _read_csv(ref_dir / "team_slug_map.csv")}

    if not observed:
        return CheckResult("mapped_slugs_exist", True, Severity.INFO,
                           "skipped -- no observed slugs to compare against")

    orphans = sorted(mapped - observed - non_prem)
    return CheckResult(
        "mapped_slugs_exist", not orphans, Severity.WARNING,
        f"{len(orphans)} mapped slug(s) never appear in the data"
        if orphans else "every mapped slug appears in the data",
        orphans,
    )


def check_club_ids_resolve(ref_dir: Path = REFERENCE_DIR) -> CheckResult:
    """Foreign keys from the slug map and lineage must exist in clubs.csv."""
    clubs = {r["club_id"] for r in _read_csv(ref_dir / "clubs.csv")}
    problems: list[str] = []

    for row in _read_csv(ref_dir / "team_slug_map.csv"):
        if row["club_id"] not in clubs:
            problems.append(f"team_slug_map: {row['slug']} -> unknown club "
                            f"'{row['club_id']}'")

    for row in _read_csv(ref_dir / "club_lineage.csv"):
        for side in ("from_club_id", "to_club_id"):
            if row[side] not in clubs:
                problems.append(f"club_lineage: unknown club '{row[side]}'")

    return CheckResult(
        "club_ids_resolve", not problems, Severity.ERROR,
        f"{len(problems)} dangling club reference(s)"
        if problems else f"all club references resolve ({len(clubs)} clubs)",
        problems,
    )


def check_no_unresolved_decisions(ref_dir: Path = REFERENCE_DIR) -> CheckResult:
    """Slug mappings still flagged REVIEW are undecided, not wrong."""
    review = [r["slug"] for r in _read_csv(ref_dir / "team_slug_map.csv")
              if r.get("confidence", "").upper() == "REVIEW"]
    return CheckResult(
        "no_unresolved_decisions", not review, Severity.WARNING,
        f"{len(review)} slug mapping(s) await a decision"
        if review else "no mappings flagged for review",
        review,
    )


def check_round_labels_are_mapped(ref_dir: Path = REFERENCE_DIR) -> CheckResult:
    """Every finals label the scrape found must have a stage.

    An unmapped finals label does not error -- it quietly becomes a
    regular-season match, so grand final counts and finals series silently
    lose matches while every total still looks plausible.
    """
    observed = _read_csv(ref_dir / "round_labels_observed.csv")
    mapped = {r["label"] for r in _read_csv(ref_dir / "round_labels.csv")}

    if not observed:
        return CheckResult(
            "round_labels_are_mapped", False, Severity.WARNING,
            "round_labels_observed.csv is missing or empty -- run the parse first",
        )

    # Reuse the parser's own classification rather than repeating its
    # patterns here: anything it calls non-premiership (the 1997 World Club
    # Challenge, trials, the old grand final challenge) is excluded from
    # premiership finals downstream and needs no stage.
    from ..parse.matches import classify_match_type
    from ..transform.finals import FinalsClassifier

    missing = sorted({
        r["label"] for r in observed
        if classify_match_type(r["label"]) == "premiership"
        and not FinalsClassifier.load(ref_dir).is_regular_season(r["label"])
        and r["label"].strip() not in mapped
    })
    return CheckResult(
        "round_labels_are_mapped", not missing, Severity.ERROR,
        f"{len(missing)} finals label(s) have no stage mapping"
        if missing else "all finals labels are mapped",
        [f"{m}  (eras: " + ", ".join(sorted({
            r["era"] for r in observed if r["label"].strip() == m})) + ")"
         for m in missing],
    )


def check_finals_decisions_resolved(ref_dir: Path = REFERENCE_DIR) -> CheckResult:
    """Round labels still flagged REVIEW are undecided, not wrong."""
    review = [r["label"] for r in _read_csv(ref_dir / "round_labels.csv")
              if r.get("confidence", "").upper() == "REVIEW"]
    return CheckResult(
        "finals_decisions_resolved", not review, Severity.WARNING,
        f"{len(review)} round label(s) await a decision"
        if review else "no round labels flagged for review",
        review,
    )


def check_lineage_is_acyclic(ref_dir: Path = REFERENCE_DIR) -> CheckResult:
    """History must not inherit in a loop.

    Only edges with inherits_history=yes matter: a cycle there would make
    an all-time total depend on itself.
    """
    edges: dict[str, list[str]] = {}
    for row in _read_csv(ref_dir / "club_lineage.csv"):
        if row.get("inherits_history", "").lower() == "yes":
            edges.setdefault(row["from_club_id"], []).append(row["to_club_id"])

    cycles: list[str] = []
    visiting: set[str] = set()
    done: set[str] = set()

    def walk(node: str, path: list[str]) -> None:
        if node in visiting:
            cycles.append(" -> ".join(path + [node]))
            return
        if node in done:
            return
        visiting.add(node)
        for nxt in edges.get(node, []):
            walk(nxt, path + [node])
        visiting.discard(node)
        done.add(node)

    for start in list(edges):
        walk(start, [])

    return CheckResult(
        "lineage_is_acyclic", not cycles, Severity.ERROR,
        f"{len(cycles)} inheritance cycle(s)" if cycles
        else f"inheritance graph is acyclic ({len(edges)} inheriting club(s))",
        cycles,
    )


# ---------------------------------------------------------------------------
# Match data invariants
# ---------------------------------------------------------------------------


def check_match_ids_unique(matches) -> CheckResult:
    """match_id is the primary key for the whole dataset."""
    ids = [m.match_id for m in matches]
    dupes = sorted({i for i in ids if ids.count(i) > 1}) if len(ids) != len(set(ids)) else []
    return CheckResult(
        "match_ids_unique", not dupes, Severity.ERROR,
        f"{len(dupes)} duplicate match_id(s)" if dupes
        else f"all {len(ids):,} match ids are unique",
        [str(i) for i in dupes],
    )


def check_dates_present(matches) -> CheckResult:
    """A match with no date cannot be placed on any timeline."""
    missing = [m.match_id for m in matches if m.match_date is None]
    return CheckResult(
        "dates_present", not missing, Severity.ERROR,
        f"{len(missing)} match(es) have no date" if missing
        else f"all {len(matches):,} matches have a date",
        [str(i) for i in missing],
    )


def check_scores_present(matches, allow_missing_from_year: int | None = None) -> CheckResult:
    """Played matches should have scores.

    Future fixtures legitimately have none, so seasons at or after
    `allow_missing_from_year` are exempt. What remains is forfeits and
    abandonments, which are real but rare -- a sudden rise means the
    parser has drifted.
    """
    missing = [
        m for m in matches
        if (m.home_score is None or m.away_score is None)
        and not (allow_missing_from_year and m.season >= allow_missing_from_year)
    ]
    ratio = len(missing) / len(matches) if matches else 0
    return CheckResult(
        "scores_present", ratio < 0.01, Severity.WARNING,
        f"{len(missing)} played match(es) have no score ({ratio:.2%})",
        [f"{m.season} #{m.match_id} {m.home_team} v {m.away_team}"
         for m in missing],
    )


def check_season_coverage(matches, expected_min: int = 100) -> CheckResult:
    """A collapsed season count is the classic sign of a broken scrape."""
    seasons = {m.season for m in matches}
    ok = len(seasons) >= expected_min
    return CheckResult(
        "season_coverage", ok, Severity.ERROR,
        f"{len(seasons)} seasons ({min(seasons, default='?')}"
        f"-{max(seasons, default='?')}), expected at least {expected_min}",
    )


def check_teams_differ(matches) -> CheckResult:
    """A club cannot play itself; this catches cell-alignment bugs."""
    bad = [m.match_id for m in matches
           if m.home_team_slug and m.home_team_slug == m.away_team_slug]
    return CheckResult(
        "teams_differ", not bad, Severity.ERROR,
        f"{len(bad)} match(es) have the same club on both sides" if bad
        else "no match has the same club on both sides",
        [str(i) for i in bad],
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

REFERENCE_CHECKS = (
    check_every_slug_is_mapped,
    check_mapped_slugs_exist,
    check_club_ids_resolve,
    check_no_unresolved_decisions,
    check_lineage_is_acyclic,
    check_round_labels_are_mapped,
    check_finals_decisions_resolved,
)


def run_reference_checks(ref_dir: Path = REFERENCE_DIR) -> list[CheckResult]:
    return [check(ref_dir) for check in REFERENCE_CHECKS]


def run_match_checks(matches, future_from: int | None = None) -> list[CheckResult]:
    return [
        check_match_ids_unique(matches),
        check_dates_present(matches),
        check_scores_present(matches, allow_missing_from_year=future_from),
        check_season_coverage(matches),
        check_teams_differ(matches),
    ]


def worst_severity(results: list[CheckResult]) -> Severity:
    failures = [r.severity for r in results if not r.passed]
    return max(failures) if failures else Severity.INFO


def exit_code(results: list[CheckResult]) -> int:
    """0 to publish, 1 to stop."""
    return 1 if worst_severity(results) >= Severity.ERROR else 0


def report(results: list[CheckResult]) -> str:
    lines = [str(r) for r in results]
    failed = [r for r in results if not r.passed]
    lines.append("")
    lines.append(
        f"{len(results) - len(failed)}/{len(results)} checks passed"
        + (f" -- worst severity {worst_severity(results).name}" if failed else "")
    )
    return "\n".join(lines)
