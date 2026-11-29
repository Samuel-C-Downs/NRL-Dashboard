"""Scratch: first real requests to rugbyleagueproject.org.

Run from the project root with the venv active:

    python scratch_fetch.py

Hits three pages, caches them to data/bronze/, and prints the first table's
markup so we can write parsers against real HTML. Safe to re-run -- completed
seasons are cached permanently, so only the first run touches the network.
"""

import logging

from bs4 import BeautifulSoup

from nrl.fetch import RLPClient

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

PAGES = [
    ("/seasons/nswrl-1994/summary.html", 1994),
    ("/seasons/nswrl-1994/results.html", 1994),
    ("/seasons/nrl-2025/results.html", 2025),
]


def preview_tables(html: str, max_tables: int = 2, max_rows: int = 4) -> None:
    """Print the first few rows of the first few tables, prettified."""
    soup = BeautifulSoup(html, "lxml")
    tables = soup.find_all("table")
    print(f"  tables found: {len(tables)}")

    for t_idx, table in enumerate(tables[:max_tables]):
        classes = table.get("class") or []
        print(f"\n  --- table {t_idx} (class={classes or 'none'}) ---")
        for row in table.find_all("tr")[:max_rows]:
            print("    " + row.prettify().replace("\n", "\n    ").rstrip())


def main() -> None:
    client = RLPClient()

    for path, season in PAGES:
        print("\n" + "=" * 70)
        print(path)
        print("=" * 70)
        try:
            result = client.get(path, season=season)
        except Exception as exc:
            print(f"  FAILED: {type(exc).__name__}: {exc}")
            continue

        print(f"  status={result.status_code}  from_cache={result.from_cache}  "
              f"bytes={len(result.text):,}")
        if result.entry:
            print(f"  cached at: {result.entry.path}")

        preview_tables(result.text)

    print("\n" + "=" * 70)
    print("cache:", client.cache.stats())


if __name__ == "__main__":
    main()
