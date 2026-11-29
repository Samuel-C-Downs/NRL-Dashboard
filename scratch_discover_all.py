"""Scratch: discover every season page and write the manifest.

Run from the project root with the venv active:

    python scratch_discover_all.py

Walks the season chain from both ends, seeds the 1997 Super League fork,
and writes reference/seasons.json. The first run fetches roughly 120 summary
pages at the configured rate -- expect about three to four minutes. Completed
seasons cache permanently, so later runs are near-instant.
"""

import logging
from collections import Counter

from nrl.fetch import RLPClient, discover_seasons, find_gaps, save_manifest, split_seasons

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")


def main() -> None:
    client = RLPClient()
    seasons = discover_seasons(client)

    if not seasons:
        print("No seasons discovered -- check the seed slug is still valid.")
        return

    years = sorted(s.year for s in seasons.values())
    print(f"\n{'=' * 70}")
    print(f"{len(seasons)} seasons, {years[0]} -> {years[-1]}")
    print("=" * 70)

    print("\n--- competition eras ---")
    eras: dict[str, list[int]] = {}
    for ref in seasons.values():
        eras.setdefault(ref.prefix, []).append(ref.year)
    for prefix, yrs in sorted(eras.items(), key=lambda kv: min(kv[1])):
        print(f"  {prefix:<16} {min(yrs)}-{max(yrs)}  ({len(yrs)} seasons)")

    gaps = find_gaps(seasons)
    print(f"\n--- gaps ({len(gaps)}) ---")
    print(f"  {gaps if gaps else 'none'}")

    splits = split_seasons(seasons)
    print(f"\n--- split years ({len(splits)}) ---")
    for year, slugs in sorted(splits.items()):
        print(f"  {year}: {', '.join(slugs)}")
    if not splits:
        print("  none -- expected 1997 to show two premierships")

    via = Counter(s.discovered_via for s in seasons.values())
    print(f"\n--- discovered via ---")
    for source, n in via.most_common():
        print(f"  {source}: {n}")

    path = save_manifest(seasons)
    print(f"\nmanifest written: {path}")


if __name__ == "__main__":
    main()
