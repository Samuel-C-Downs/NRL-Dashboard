"""Scratch: parse the cached season pages and eyeball the result.

Run from the project root with the venv active:

    python scratch_parse.py

Reads from data/bronze (fetching only if a page is missing), parses it, and
prints a summary plus anything that looks wrong. No network unless the cache
is cold.
"""

import logging
from collections import Counter

from nrl.fetch import RLPClient
from nrl.parse import parse_season_results

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

SEASONS = [("nswrl-1994", 1994), ("nrl-2025", 2025)]


def report(slug: str, season: int, matches: list) -> None:
    print(f"\n{'=' * 70}\n{slug}: {len(matches)} matches\n{'=' * 70}")

    for m in matches[:5]:
        print(f"  #{m.match_id} {m.match_date} {str(m.round_label):<14} "
              f"{str(m.home_team):>22} {str(m.home_score):>3} - "
              f"{str(m.away_score):<3} {str(m.away_team):<22} "
              f"@ {str(m.venue_name):<12} {m.attendance}")

    # Data-quality signals. Anything non-zero here needs a look before we
    # trust the parser on all 118 seasons.
    problems = {
        "no date": sum(m.match_date is None for m in matches),
        "no score": sum(m.home_score is None or m.away_score is None for m in matches),
        "no venue": sum(m.venue_id is None for m in matches),
        "no crowd": sum(m.attendance is None for m in matches),
        "no round": sum(m.round_label is None for m in matches),
        "dupe ids": len(matches) - len({m.match_id for m in matches}),
    }
    print("\n  quality:", ", ".join(f"{k}={v}" for k, v in problems.items()))

    rounds = Counter(m.round_label for m in matches)
    print(f"  rounds: {len(rounds)} distinct, "
          f"finals-ish: {[r for r in rounds if r and 'Round' not in r]}")

    teams = {m.home_team_slug for m in matches} | {m.away_team_slug for m in matches}
    print(f"  team slugs ({len(teams)}): {sorted(t for t in teams if t)}")

    if matches:
        dates = [m.match_date for m in matches if m.match_date]
        print(f"  date range: {min(dates)} -> {max(dates)}")


def main() -> None:
    client = RLPClient()
    for slug, season in SEASONS:
        result = client.get(f"/seasons/{slug}/results.html", season=season)
        report(slug, season, parse_season_results(result.text, season, slug))


if __name__ == "__main__":
    main()
