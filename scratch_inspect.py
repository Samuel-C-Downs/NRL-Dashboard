"""Scratch: dump the structure of one page, to debug a parser mismatch.

    python scratch_inspect.py /seasons/super-league-1997/results.html 1997

Prints every table with its classes and row counts, how many rows look like
match rows, and the raw markup of the first few rows -- enough to see why a
page that looks fine returns nothing.
"""

import sys

from bs4 import BeautifulSoup

from nrl.fetch import RLPClient
from nrl.parse.matches import _is_match_row


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "/seasons/super-league-1997/results.html"
    season = int(sys.argv[2]) if len(sys.argv) > 2 else None

    client = RLPClient()
    try:
        result = client.get(path, season=season)
    except Exception as exc:
        print(f"FAILED {type(exc).__name__}: {exc}")
        return

    print(f"{path}\n  status={result.status_code} from_cache={result.from_cache} "
          f"bytes={len(result.text):,}\n")

    soup = BeautifulSoup(result.text, "lxml")

    tables = soup.find_all("table")
    print(f"--- tables ({len(tables)}) ---")
    for i, t in enumerate(tables):
        rows = t.find_all("tr")
        match_rows = [r for r in rows if _is_match_row(r)]
        team_cells = len(t.select("td.team"))
        match_links = len(t.select('a[href^="/matches/"]'))
        print(f"  [{i}] class={t.get('class') or '-'}  rows={len(rows)}  "
              f"match_rows={len(match_rows)}  td.team={team_cells}  "
              f"/matches/ links={match_links}")

    # Site-wide: are there match links anywhere outside a table?
    print(f"\n--- /matches/ links on the whole page: "
          f"{len(soup.select('a[href^=\"/matches/\"]'))} ---")

    target = soup.select_one("table.list") or (tables[0] if tables else None)
    if target is None:
        print("\nNo table at all. First 1500 chars of body:\n")
        body = soup.find("body")
        print((body.prettify() if body else result.text)[:1500])
        return

    print(f"\n--- first 6 rows of {'table.list' if target.get('class') else 'table[0]'} ---")
    for row in target.find_all("tr")[:6]:
        flag = "MATCH" if _is_match_row(row) else "     "
        text = " | ".join(c.get_text(strip=True) for c in row.find_all(["td", "th"]))
        print(f"  {flag}  {text[:150]}")

    print("\n--- raw markup: first 2 rows containing a /matches/ link ---")
    shown = 0
    for row in target.find_all("tr"):
        if row.select_one('a[href^="/matches/"]') is None:
            continue
        print("  " + row.prettify().replace("\n", "\n  ")[:2200].rstrip())
        print()
        shown += 1
        if shown == 2:
            break
    if shown == 0:
        print("  (no row contains a /matches/ link)")


if __name__ == "__main__":
    main()
