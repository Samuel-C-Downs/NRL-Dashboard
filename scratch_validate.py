"""Scratch: run the validation gate.

    python scratch_validate.py              # reference tables only (instant)
    python scratch_validate.py --full       # also re-parse and check the data

Exits non-zero if anything is ERROR, so it works as a CI gate between the
build and publish stages.
"""

import argparse
import sys

from nrl.validate import exit_code, report, run_match_checks, run_reference_checks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true",
                    help="also parse every season and check the matches")
    args = ap.parse_args()

    results = run_reference_checks()
    print("REFERENCE TABLES")
    print("-" * 72)
    print(report(results))

    if args.full:
        from nrl.config import current_season
        from nrl.fetch import RLPClient, load_manifest
        from nrl.parse import parse_season_results

        client = RLPClient()
        matches = []
        for ref in sorted(load_manifest().values(), key=lambda s: s.year):
            try:
                page = client.get(ref.results_path, season=ref.year)
                matches += parse_season_results(page.text, ref.year, ref.slug)
            except Exception as exc:
                print(f"  could not parse {ref.slug}: {exc}")

        print("\n\nMATCH DATA")
        print("-" * 72)
        match_results = run_match_checks(
            matches, future_from=current_season() + 1)
        print(report(match_results))
        results += match_results

    return exit_code(results)


if __name__ == "__main__":
    sys.exit(main())
