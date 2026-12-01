"""Parse rugbyleagueproject season results pages into Match records.

The page is one flat `table.list` where structure is carried by interspersed
header rows:

    <th> 1994 NSWRL Winfield Cup      <- competition
    <th> Round 1                      <- round
    <td> ...match...                  <- belongs to Round 1
    <td> ...match...
    <th> Round 2                      <- round changes
    <td> ...match...

So we walk rows in document order, updating "current competition" and
"current round" as we pass headers, and attach that state to each match row.

Cells are located by CSS class and href prefix rather than column index --
the column count drifts between eras and index-based parsing breaks silently.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, asdict
from datetime import date

from bs4 import BeautifulSoup, Tag

log = logging.getLogger(__name__)

# "Mar 11" -> month + day;  "11" -> day only, month carried from a prior row.
_MONTH_DAY = re.compile(r"^([A-Za-z]{3})\w*\s+(\d{1,2})$")
_DAY_ONLY = re.compile(r"^(\d{1,2})$")
_ROUND_NUM = re.compile(r"round\s+(\d+)", re.IGNORECASE)
_TRAILING_ID = re.compile(r"/(\d+)/?$")

# A team link inside a season: /seasons/<slug>/<team>/summary.html (3 parts).
# Used to find team cells on pages that omit class="team".
_TEAM_HREF = re.compile(r"^/seasons/[^/]+/[^/]+/summary\.html$")

# Some season pages interleave month headers ("March 1997") with round
# headers. Treating one as a round label silently mislabels every match
# until the next real round header.
_MONTH_HEADER = re.compile(
    r"^(January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+\d{4}$",
    re.IGNORECASE,
)

# Not every match on a season page is a premiership match. 1997's Super
# League page carries the whole World Club Challenge against English clubs,
# and the early years include the odd trial. Classifying them here keeps
# exhibition results out of ladders and ratings -- and keeps non-premiership
# clubs out of the team mapping table.
#
# This is a derivation from the round label, not source data. It is
# deliberately conservative: anything unrecognised stays "premiership".
_MATCH_TYPES: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"world\s*club", re.IGNORECASE), "world_club_challenge"),
    (re.compile(r"\btrial\b", re.IGNORECASE), "trial"),
    # NOTE: "Grand Final Chall." is NOT here, and was for a while. Under the
    # Right of Challenge (1926-1953) a minor premier who lost the final could
    # challenge for the title, and that challenge was the decider -- not an
    # exhibition. All 12 in the source fall between 1930 and 1952, the label
    # never appears in the modern game, and the 1930 instance is the match
    # that made Western Suburbs premiers (27-2 over St George, 4 October).
    # Excluding them handed the premiership to the wrong club in seven
    # seasons, so they are ordinary premiership finals and the finals
    # classifier gives them a stage of their own.
)

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


@dataclass
class Match:
    """One match. `match_id` is RLP's own stable ID -- use it as the PK."""

    match_id: int
    season: int
    season_slug: str

    competition_id: int | None = None
    competition_name: str | None = None

    round_label: str | None = None
    round_number: int | None = None

    match_date: date | None = None
    kickoff: str | None = None

    home_team: str | None = None
    home_team_slug: str | None = None
    home_score: int | None = None

    away_team: str | None = None
    away_team_slug: str | None = None
    away_score: int | None = None

    referee_id: int | None = None
    referee_name: str | None = None

    venue_id: int | None = None
    venue_name: str | None = None

    attendance: int | None = None

    # Derived, not scraped. See _MATCH_TYPES.
    match_type: str = "premiership"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["match_date"] = self.match_date.isoformat() if self.match_date else None
        return d


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def classify_match_type(round_label: str | None) -> str:
    """premiership | world_club_challenge | trial, from the round label."""
    if not round_label:
        return "premiership"
    for pattern, kind in _MATCH_TYPES:
        if pattern.search(round_label):
            return kind
    return "premiership"


def _text(node: Tag | None) -> str | None:
    if node is None:
        return None
    value = node.get_text(strip=True)
    # RLP uses "-" as an empty marker in numeric columns.
    return value if value and value != "-" else None


def _int(value: str | None) -> int | None:
    """Parse an int, tolerating thousands separators and empty markers."""
    if not value:
        return None
    cleaned = value.replace(",", "").replace("+", "").strip()
    try:
        return int(cleaned)
    except ValueError:
        return None


def _id_from_href(node: Tag | None) -> int | None:
    """Pull the trailing numeric ID out of /matches/6547, /venues/1, etc."""
    if node is None:
        return None
    match = _TRAILING_ID.search(node.get("href", ""))
    return int(match.group(1)) if match else None


def _team_slug(anchor: Tag | None) -> str | None:
    """/seasons/nswrl-1994/easts/summary.html -> 'easts'

    Note this is season-scoped and NOT canonical -- the same club slugs
    differently across eras. Resolving these is the job of transform/teams.py.
    """
    if anchor is None:
        return None
    parts = [p for p in anchor.get("href", "").split("/") if p]
    # ['seasons', 'nswrl-1994', 'easts', 'summary.html']
    return parts[2] if len(parts) >= 3 and parts[0] == "seasons" else None


def _parse_date(text: str | None, season: int, carried_month: int | None
                ) -> tuple[date | None, int | None]:
    """Return (date, month_to_carry_forward).

    RLP prints the month only when it changes, so a bare "11" inherits the
    month from the row above it.
    """
    if not text:
        return None, carried_month

    if m := _MONTH_DAY.match(text):
        month = _MONTHS.get(m.group(1).lower())
        day = int(m.group(2))
        if month is None:
            return None, carried_month
        try:
            return date(season, month, day), month
        except ValueError:
            log.warning("Invalid date %s-%s-%s", season, month, day)
            return None, month

    if (m := _DAY_ONLY.match(text)) and carried_month:
        try:
            return date(season, carried_month, int(m.group(1))), carried_month
        except ValueError:
            return None, carried_month

    return None, carried_month


# ---------------------------------------------------------------------------
# row classification
# ---------------------------------------------------------------------------


def _team_cells(row: Tag) -> list[Tag]:
    """The two team cells of a match row, or [] if this isn't one.

    Most pages mark them `td.team`. The 1997 Super League season uses
    `table.list.is`, where the cells carry no class and are identified only
    by holding a link to a team's season page.
    """
    cells = row.select("td.team")
    if len(cells) == 2:
        return cells

    cells = [td for td in row.find_all("td", recursive=False)
             if td.find("a", href=_TEAM_HREF)]
    return cells if len(cells) == 2 else []


def _is_match_row(row: Tag) -> bool:
    """A match row has exactly two team cells and a link to /matches/N."""
    return bool(_team_cells(row)) and row.select_one('a[href^="/matches/"]') is not None


def _header_kind(row: Tag) -> tuple[str, Tag] | None:
    """Classify a <th> row as a competition or round header."""
    th = row.find("th")
    if th is None:
        return None
    if th.find("h3") is not None:
        return ("competition", th)

    label = th.get_text(strip=True)
    if _MONTH_HEADER.match(label):
        return ("month", th)

    return ("round", th)


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------


def parse_season_results(html: str, season: int, season_slug: str) -> list[Match]:
    """Parse a /seasons/{slug}/results.html page into Match records."""
    soup = BeautifulSoup(html, "lxml")
    table = soup.select_one("table.list")
    if table is None:
        raise ValueError(f"No table.list found for {season_slug} -- page layout may have changed")

    matches: list[Match] = []
    competition_id: int | None = None
    competition_name: str | None = None
    round_label: str | None = None
    round_number: int | None = None
    carried_month: int | None = None
    competitions: dict[int, str] = {}

    for row in table.find_all("tr"):
        if _is_match_row(row):
            match = _parse_match_row(
                row, season, season_slug, carried_month,
                competition_id, competition_name, round_label, round_number,
                competitions,
            )
            if match:
                matches.append(match)
                if match.match_date:
                    carried_month = match.match_date.month
            continue

        header = _header_kind(row)
        if header is None:
            continue

        kind, th = header
        if kind == "month":
            continue  # a date separator, not a round
        if kind == "competition":
            link = th.select_one('a[href^="/competitions/"]')
            competition_id = _id_from_href(link)
            competition_name = _text(link) or _text(th)
            if competition_id is not None and competition_name:
                competitions[competition_id] = competition_name
        else:
            label = _text(th)
            if label:
                round_label = label
                m = _ROUND_NUM.search(label)
                round_number = int(m.group(1)) if m else None

    log.info("%s: parsed %d matches", season_slug, len(matches))
    return matches


def _parse_match_row(
    row: Tag,
    season: int,
    season_slug: str,
    carried_month: int | None,
    competition_id: int | None,
    competition_name: str | None,
    round_label: str | None,
    round_number: int | None,
    competitions: dict[int, str],
) -> Match | None:
    match_id = _id_from_href(row.select_one('a[href^="/matches/"]'))
    if match_id is None:
        return None

    # Teams, and the score cell immediately following each.
    team_cells = _team_cells(row)
    if len(team_cells) != 2:
        return None
    home_cell, away_cell = team_cells[0], team_cells[1]
    home_anchor = home_cell.find("a")
    away_anchor = away_cell.find("a")

    home_score = _int(_text(home_cell.find_next_sibling("td")))
    away_score = _int(_text(away_cell.find_next_sibling("td")))

    # Date sits in the only right-aligned cell; kickoff/day is the next one.
    date_cell = row.select_one('td[align="right"]')
    match_date, _ = _parse_date(_text(date_cell), season, carried_month)
    kickoff = _text(date_cell.find_next_sibling("td")) if date_cell else None

    # Referees are /referees/ on most pages and /officials/ on others.
    referee = row.select_one('a[href^="/referees/"], a[href^="/officials/"]')
    venue = row.select_one('a[href^="/venues/"]')

    # Attendance is the last numeric cell; the score cells are also td.n,
    # so take the final one rather than a fixed index.
    numeric_cells = row.select("td.n")
    attendance = _int(_text(numeric_cells[-1])) if len(numeric_cells) >= 3 else None

    # A season page can span several competitions (pre-season cups, the 1997
    # ARL/Super League split), so trust the row's own competition link for the
    # ID. Names come from the registry: rows carry a short form ("NSWRL 1994")
    # while headers carry the full one ("1994 NSWRL Winfield Cup"), and the
    # first row of each section has an empty duplicate anchor. Preferring the
    # registry keeps one name per competition instead of alternating forms.
    for anchor in row.select('a[href^="/competitions/"]'):
        row_comp_id = _id_from_href(anchor)
        if row_comp_id is None:
            continue
        competition_id = row_comp_id
        competition_name = competitions.get(row_comp_id) or _text(anchor) or competition_name
        break

    return Match(
        match_id=match_id,
        season=season,
        season_slug=season_slug,
        competition_id=competition_id,
        competition_name=competition_name,
        round_label=round_label,
        round_number=round_number,
        match_date=match_date,
        kickoff=kickoff,
        home_team=_text(home_anchor) or _text(home_cell),
        home_team_slug=_team_slug(home_anchor),
        home_score=home_score,
        away_team=_text(away_anchor) or _text(away_cell),
        away_team_slug=_team_slug(away_anchor),
        away_score=away_score,
        referee_id=_id_from_href(referee),
        referee_name=_text(referee),
        venue_id=_id_from_href(venue),
        venue_name=_text(venue),
        attendance=attendance,
        match_type=classify_match_type(round_label),
    )
