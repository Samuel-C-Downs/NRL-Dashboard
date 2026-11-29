"""Central configuration for the NRL pipeline.

Everything tunable lives here so the fetch/parse/build stages share one source
of truth. Environment variables let CI override paths and contact details
without code changes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.environ.get("NRL_DATA_DIR", PROJECT_ROOT / "data"))
BRONZE_DIR = DATA_DIR / "bronze"   # raw gzipped HTML, gitignored
SILVER_DIR = DATA_DIR / "silver"   # parsed parquet, committed
GOLD_DIR = DATA_DIR / "gold"       # marts + duckdb, committed

REFERENCE_DIR = PROJECT_ROOT / "reference"

# --------------------------------------------------------------------------
# Source
# --------------------------------------------------------------------------

BASE_URL = "https://www.rugbyleagueproject.org"

# Rugby League Project is run by three volunteers. Identify yourself properly
# so they can contact you instead of blocking you.
CONTACT = os.environ.get("NRL_CONTACT", "you@example.com")
USER_AGENT = f"nrl-dashboard/0.1 (personal analytics project; contact: {CONTACT})"

# --------------------------------------------------------------------------
# Season completion
# --------------------------------------------------------------------------
# A finished season's pages never change again, so they are cached forever.
# The in-progress season changes weekly. The NRL grand final is early October;
# we wait until November to be safe about finals, awards and stat corrections.

SEASON_CLOSED_FROM_MONTH = 11


def is_season_complete(season: int, today: date | None = None) -> bool:
    """True if `season` is finished and its pages can be cached permanently."""
    today = today or date.today()
    if season < today.year:
        return True
    return season == today.year and today.month >= SEASON_CLOSED_FROM_MONTH


def current_season(today: date | None = None) -> int:
    """The season currently in progress (or the most recent one)."""
    today = today or date.today()
    # Jan-Feb is pre-season; the "current" season is still last year's until
    # the new one kicks off in March.
    return today.year if today.month >= 3 else today.year - 1


# --------------------------------------------------------------------------
# Fetch behaviour
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FetchConfig:
    """Tuning knobs for the HTTP client."""

    base_url: str = BASE_URL
    user_agent: str = USER_AGENT

    # Politeness. min_interval is a floor between requests; robots.txt
    # Crawl-delay wins if it asks for something slower.
    min_interval: float = 1.5
    jitter: float = 0.5
    respect_robots: bool = True

    # Resilience
    timeout: float = 20.0
    max_retries: int = 4
    backoff_base: float = 2.0
    backoff_cap: float = 60.0

    # Freshness. None means "never expires".
    completed_season_ttl: timedelta | None = None
    current_season_ttl: timedelta = timedelta(hours=12)
    default_ttl: timedelta = timedelta(days=7)

    def ttl_for_season(self, season: int | None) -> timedelta | None:
        """Pick a cache TTL based on whether the season is finished."""
        if season is None:
            return self.default_ttl
        if is_season_complete(season):
            return self.completed_season_ttl
        return self.current_season_ttl


DEFAULT_FETCH_CONFIG = FetchConfig()
