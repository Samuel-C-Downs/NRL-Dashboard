"""Season discovery: work out which season pages exist, without guessing.

Rugby League Project has no page that indexes every season of the premiership,
but each season's summary page carries a `div.related` block linking the
previous and next season. Walking that chain discovers the whole history and
crosses era renames for free:

    nswrl-1993  <->  nswrl-1994  <->  arl-1995  ...  nrl-2025  <->  nrl-2026

Two things the chain cannot do, handled explicitly below:

* **The 1997 split.** The ARL and Super League ran parallel premierships. The
  ARL chain runs straight past Super League, so that season is seeded by hand.
* **Era prefixes.** We never generate a slug ourselves -- prefixes are read off
  discovered links. Guessing "nswrl-1995" would 404; the real page is
  "arl-1995".

Selection is by container class, not by the words "See also": on modern pages
that text sits in a submenu linking the NRLW competition, not seasons.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, asdict, field
from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup

from ..config import REFERENCE_DIR, current_season
from .client import FetchError, NotFoundError, RLPClient

log = logging.getLogger(__name__)

# /seasons/<slug>/summary.html  -- two path parts.
# A team page has three: /seasons/<slug>/<team>/summary.html
SEASON_LINK = re.compile(r"^/seasons/([^/]+)/summary\.html$")

# Slugs end in a four-digit year: nswrl-1994, arl-1995, super-league-1997.
SLUG_YEAR = re.compile(r"^(?P<prefix>.+?)-(?P<year>\d{4})$")

# Where the chain starts. Any real season works; a recent one reaches the
# modern end quickly and then walks back through the whole history.
DEFAULT_SEED = "nrl-2025"

# Seasons the chain provably cannot reach. Each is tried once; a 404 is
# logged and skipped rather than failing the crawl, since these are guesses
# about URL shape in a way the chain-discovered slugs are not.
FORK_SEEDS = (
    "super-league-1997",
)

# The premiership began in 1908. Anything earlier means we have wandered into
# another competition's chain and should stop.
EARLIEST_SEASON = 1908


@dataclass
class SeasonRef:
    """One discovered season page."""

    slug: str
    year: int
    prefix: str                       # nswrl, arl, super-league, nrl
    title: str | None = None          # "1994 NSWRL Winfield Cup"
    discovered_via: str = "chain"     # chain | fork-seed | seed
    neighbours: list[str] = field(default_factory=list)

    @property
    def summary_path(self) -> str:
        return f"/seasons/{self.slug}/summary.html"

    @property
    def results_path(self) -> str:
        return f"/seasons/{self.slug}/results.html"


def parse_slug(slug: str) -> tuple[str, int] | None:
    """'arl-1995' -> ('arl', 1995). Returns None if the slug has no year."""
    m = SLUG_YEAR.match(slug)
    if not m:
        return None
    return m.group("prefix"), int(m.group("year"))


def extract_season_links(html: str) -> dict[str, str]:
    """Season slugs linked from a page's `div.related` blocks -> link text.

    Scoped to `div.related` deliberately. The page links many other seasons
    (team pages, other competitions); only this block holds the chain.
    """
    soup = BeautifulSoup(html, "lxml")
    found: dict[str, str] = {}

    for block in soup.select("div.related"):
        for anchor in block.find_all("a", href=True):
            m = SEASON_LINK.match(anchor["href"])
            if m:
                # First text wins; the block can repeat a link.
                found.setdefault(m.group(1), anchor.get_text(strip=True))

    return found


def discover_seasons(
    client: RLPClient,
    seed: str = DEFAULT_SEED,
    fork_seeds: tuple[str, ...] = FORK_SEEDS,
    earliest: int = EARLIEST_SEASON,
    latest: int | None = None,
) -> dict[str, SeasonRef]:
    """Walk the season chain outwards from `seed` and return every season found.

    Breadth-first over the prev/next links, so it reaches both ends regardless
    of where it starts. Each summary page is fetched once and cached; completed
    seasons are then cached permanently, so a re-run costs almost nothing.
    """
    latest = latest or current_season() + 1  # next season's page often exists

    found: dict[str, SeasonRef] = {}
    queue: list[tuple[str, str]] = [(seed, "seed")]
    queue += [(s, "fork-seed") for s in fork_seeds]
    seen: set[str] = {slug for slug, _ in queue}

    while queue:
        slug, via = queue.pop(0)

        parsed = parse_slug(slug)
        if parsed is None:
            log.debug("skipping slug with no year: %s", slug)
            continue
        prefix, year = parsed

        if not (earliest <= year <= latest):
            log.debug("skipping %s -- outside %s..%s", slug, earliest, latest)
            continue

        path = f"/seasons/{slug}/summary.html"
        try:
            result = client.get(path, season=year)
        except NotFoundError:
            # Expected for fork seeds, which are guesses. Not for chain links.
            level = log.info if via == "fork-seed" else log.warning
            level("no page at %s (%s)", path, via)
            continue
        except FetchError as exc:
            log.error("could not fetch %s: %s", path, exc)
            continue

        neighbours = extract_season_links(result.text)
        # A page links itself in some layouts; drop that.
        neighbours.pop(slug, None)

        found[slug] = SeasonRef(
            slug=slug,
            year=year,
            prefix=prefix,
            title=neighbours.get(slug) or _page_title(result.text),
            discovered_via=via,
            neighbours=sorted(neighbours),
        )

        for neighbour in neighbours:
            if neighbour not in seen:
                seen.add(neighbour)
                queue.append((neighbour, "chain"))

    log.info("discovered %d seasons (%s-%s)", len(found),
             min((s.year for s in found.values()), default="?"),
             max((s.year for s in found.values()), default="?"))
    return found


def _page_title(html: str) -> str | None:
    soup = BeautifulSoup(html, "lxml")
    h1 = soup.find("h1")
    return h1.get_text(strip=True) if h1 else None


def find_gaps(seasons: dict[str, SeasonRef]) -> list[int]:
    """Years between the earliest and latest discovered with no season page.

    A real gap is worth investigating (a wartime suspension, a crawl that
    stalled); it should not pass silently into the pipeline.
    """
    if not seasons:
        return []
    years = {s.year for s in seasons.values()}
    return [y for y in range(min(years), max(years) + 1) if y not in years]


def split_seasons(seasons: dict[str, SeasonRef]) -> dict[int, list[str]]:
    """Years with more than one premiership -- 1997's ARL / Super League fork."""
    by_year: dict[int, list[str]] = {}
    for ref in seasons.values():
        by_year.setdefault(ref.year, []).append(ref.slug)
    return {y: sorted(s) for y, s in by_year.items() if len(s) > 1}


def save_manifest(seasons: dict[str, SeasonRef], path: Path | None = None) -> Path:
    """Write the discovered seasons to a committed JSON manifest.

    Version-controlling this means a future crawl that loses seasons shows up
    as a diff rather than as quietly missing data.
    """
    path = path or REFERENCE_DIR / "seasons.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    ordered = sorted(seasons.values(), key=lambda s: (s.year, s.slug))
    payload = {
        "generated": date.today().isoformat(),
        "count": len(ordered),
        "year_range": [ordered[0].year, ordered[-1].year] if ordered else [],
        "gaps": find_gaps(seasons),
        "split_years": split_seasons(seasons),
        "seasons": [asdict(s) for s in ordered],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_manifest(path: Path | None = None) -> dict[str, SeasonRef]:
    """Read the manifest written by `save_manifest`."""
    path = path or REFERENCE_DIR / "seasons.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return {s["slug"]: SeasonRef(**s) for s in data["seasons"]}
