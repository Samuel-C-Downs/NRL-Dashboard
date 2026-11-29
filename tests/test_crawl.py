"""Season discovery tests.

Link extraction runs against fixtures built from real RLP markup. The chain
walk runs against a fake client, so no network is touched.
"""

from pathlib import Path

import pytest

from nrl.fetch.crawl import (
    SeasonRef,
    discover_seasons,
    extract_season_links,
    find_gaps,
    parse_slug,
    split_seasons,
)

FIXTURES = Path(__file__).parent / "fixtures"


def fx(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


# --- slug parsing ---------------------------------------------------------


@pytest.mark.parametrize("slug,expected", [
    ("nswrl-1994", ("nswrl", 1994)),
    ("arl-1995", ("arl", 1995)),
    ("super-league-1997", ("super-league", 1997)),
    ("nrl-2025", ("nrl", 2025)),
    ("no-year-here", None),
])
def test_parse_slug(slug, expected):
    assert parse_slug(slug) == expected


# --- link extraction ------------------------------------------------------


def test_extracts_chain_from_1994():
    links = extract_season_links(fx("summary_related_1994.html"))
    assert set(links) == {"nswrl-1993", "arl-1995"}


def test_chain_crosses_era_rename():
    """1994's next season is arl-1995, not nswrl-1995 -- never generate slugs."""
    links = extract_season_links(fx("summary_related_1994.html"))
    assert "arl-1995" in links
    assert "nswrl-1995" not in links


def test_ignores_team_pages():
    """Team links are /seasons/<slug>/<team>/summary.html -- three parts."""
    links = extract_season_links(fx("summary_related_1994.html"))
    assert not any("canterbury" in slug for slug in links)


def test_ignores_submenu_on_modern_pages():
    """2025's 'See also' text is an NRLW submenu, not the season chain."""
    links = extract_season_links(fx("summary_related_2025.html"))
    assert set(links) == {"nrl-2024", "nrl-2026"}


def test_duplicate_related_blocks_collapse():
    """1994 carries the chain twice; it should still yield two seasons."""
    assert len(extract_season_links(fx("summary_related_1994.html"))) == 2


# --- chain walk -----------------------------------------------------------


class FakeClient:
    """Serves a small synthetic chain, including a 1997 fork."""

    def __init__(self):
        self.pages = {
            "arl-1996": ["arl-1997"],
            "arl-1997": ["arl-1996", "nrl-1998"],
            "nrl-1998": ["arl-1997", "nrl-1999"],
            "nrl-1999": ["nrl-1998"],
            # Reachable only as an explicit seed -- the ARL chain skips it.
            "super-league-1997": ["arl-1997"],
        }
        self.requested: list[str] = []

    def get(self, path, season=None, **kwargs):
        self.requested.append(path)
        slug = path.split("/")[2]
        if slug not in self.pages:
            from nrl.fetch.client import NotFoundError
            raise NotFoundError(f"404: {path}")
        links = "".join(
            f'<li><a href="/seasons/{s}/summary.html">{s}</a></li>'
            for s in self.pages[slug]
        )
        html = f'<html><body><div class="related"><ul>{links}</ul></div></body></html>'
        return type("R", (), {"text": html, "from_cache": True})()


def test_walks_chain_in_both_directions():
    client = FakeClient()
    found = discover_seasons(client, seed="nrl-1998", fork_seeds=(), latest=2026)
    assert set(found) == {"arl-1996", "arl-1997", "nrl-1998", "nrl-1999"}


def test_fork_seed_reaches_super_league():
    client = FakeClient()
    found = discover_seasons(client, seed="nrl-1998",
                             fork_seeds=("super-league-1997",), latest=2026)
    assert "super-league-1997" in found
    assert found["super-league-1997"].discovered_via == "fork-seed"


def test_missing_fork_seed_does_not_break_crawl():
    client = FakeClient()
    found = discover_seasons(client, seed="nrl-1998",
                             fork_seeds=("does-not-exist-1997",), latest=2026)
    assert len(found) == 4


def test_each_page_fetched_once():
    client = FakeClient()
    discover_seasons(client, seed="nrl-1998", fork_seeds=(), latest=2026)
    assert len(client.requested) == len(set(client.requested))


def test_respects_year_bounds():
    client = FakeClient()
    found = discover_seasons(client, seed="nrl-1998", fork_seeds=(),
                             earliest=1998, latest=2026)
    assert set(found) == {"nrl-1998", "nrl-1999"}


# --- reporting helpers ----------------------------------------------------


def _refs(*pairs):
    return {slug: SeasonRef(slug=slug, year=year, prefix=slug.rsplit("-", 1)[0])
            for slug, year in pairs}


def test_find_gaps():
    seasons = _refs(("nrl-1998", 1998), ("nrl-2000", 2000))
    assert find_gaps(seasons) == [1999]


def test_split_year_detected():
    seasons = _refs(("arl-1997", 1997), ("super-league-1997", 1997),
                    ("nrl-1998", 1998))
    assert split_seasons(seasons) == {1997: ["arl-1997", "super-league-1997"]}
