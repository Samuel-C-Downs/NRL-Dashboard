"""Scratch: inspect how a season page links to other seasons.

Run from the project root with the venv active:

    python scratch_discover.py

Reads the cached summary pages (fetching only what is missing) and dumps
every season-level link plus the markup around them, so we can write
fetch/crawl.py against real structure instead of guesses.
"""

import logging
import re

from bs4 import BeautifulSoup

from nrl.fetch import RLPClient

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

PAGES = [
    ("/seasons/nswrl-1994/summary.html", 1994),
    ("/seasons/nrl-2025/summary.html", 2025),
]

# A season link has two path parts: /seasons/<slug>/summary.html
# A team link has three:            /seasons/<slug>/<team>/summary.html
SEASON_LINK = re.compile(r"^/seasons/([^/]+)/summary\.html$")


def inspect(path: str, html: str) -> None:
    print(f"\n{'=' * 72}\n{path}\n{'=' * 72}")
    soup = BeautifulSoup(html, "lxml")

    # 1. Every season-level link on the page, with the ancestor chain so we
    #    can see which container holds them.
    print("\n--- season-level links ---")
    found = False
    for a in soup.find_all("a", href=True):
        m = SEASON_LINK.match(a["href"])
        if not m:
            continue
        found = True
        parents = " > ".join(
            f"{p.name}.{'.'.join(p.get('class', [])) or '-'}"
            for p in reversed(list(a.parents))
            if p.name in {"div", "section", "nav", "ul", "table", "td", "p", "aside"}
        )
        print(f"  {m.group(1):<24} text={a.get_text(strip=True)!r}")
        print(f"      in: {parents or '(no container)'}")

    if not found:
        print("  none found -- season links may use a different URL shape")

    # 2. Anything that looks like a 'See also' / related block, printed raw.
    print("\n--- candidate 'see also' containers ---")
    for node in soup.find_all(string=re.compile(r"see\s*also", re.IGNORECASE)):
        block = node.find_parent(["div", "section", "aside", "table", "ul"])
        if block is None:
            continue
        snippet = block.prettify()
        print(f"\n  [{block.name}.{'.'.join(block.get('class', [])) or '-'}]")
        print("    " + snippet[:1800].replace("\n", "\n    ").rstrip())
        break
    else:
        print("  no 'see also' text found")

    # 3. Calendar links, the fallback discovery route.
    cal = {a["href"] for a in soup.find_all("a", href=True)
           if a["href"].startswith("/calendar/")}
    print(f"\n--- calendar links ({len(cal)}) ---")
    for href in sorted(cal)[:8]:
        print(f"  {href}")
    if len(cal) > 8:
        print(f"  ... and {len(cal) - 8} more")


def main() -> None:
    client = RLPClient()
    for path, season in PAGES:
        try:
            result = client.get(path, season=season)
        except Exception as exc:
            print(f"\n{path}: FAILED {type(exc).__name__}: {exc}")
            continue
        print(f"\n(from_cache={result.from_cache})")
        inspect(path, result.text)


if __name__ == "__main__":
    main()
