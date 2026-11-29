"""Polite, cache-aware HTTP client for rugbyleagueproject.org.

Responsibilities, in order of importance:

1. Never hit the server when a fresh cached copy exists.
2. Never hit the server faster than the configured floor (or robots.txt
   Crawl-delay, whichever is slower).
3. Use conditional requests so unchanged pages cost a 304 instead of a
   full download.
4. Back off and retry on transient failures instead of dying mid-crawl.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass
from datetime import timedelta
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import requests

from ..config import BRONZE_DIR, DEFAULT_FETCH_CONFIG, FetchConfig
from .cache import BronzeCache, CacheEntry

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}


class FetchError(RuntimeError):
    """Raised when a URL could not be retrieved after all retries."""


class NotFoundError(FetchError):
    """Raised on a 404 -- usually means a URL pattern guess was wrong."""


@dataclass
class FetchResult:
    url: str
    text: str
    from_cache: bool
    status_code: int
    entry: CacheEntry | None = None


class RateLimiter:
    """Enforces a minimum interval between calls, with jitter.

    Jitter matters: a perfectly regular 1.5s heartbeat looks more like a bot
    than a slightly irregular one, and some WAFs treat it that way.
    """

    def __init__(self, min_interval: float, jitter: float = 0.0):
        self.min_interval = min_interval
        self.jitter = jitter
        self._last = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            target = self.min_interval + random.uniform(0, self.jitter)
            elapsed = time.monotonic() - self._last
            if elapsed < target:
                time.sleep(target - elapsed)
            self._last = time.monotonic()


class RLPClient:
    """HTTP client wired to the bronze cache."""

    def __init__(
        self,
        cache: BronzeCache | None = None,
        config: FetchConfig = DEFAULT_FETCH_CONFIG,
        session: requests.Session | None = None,
    ):
        self.config = config
        self.cache = cache or BronzeCache(BRONZE_DIR)
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "User-Agent": config.user_agent,
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Language": "en-AU,en;q=0.9",
            }
        )
        self.limiter = RateLimiter(config.min_interval, config.jitter)
        self._robots: RobotFileParser | None = None
        self._robots_loaded = False

    # -- robots ------------------------------------------------------------

    def _load_robots(self) -> None:
        if self._robots_loaded:
            return
        self._robots_loaded = True

        robots_url = urljoin(self.config.base_url, "/robots.txt")
        parser = RobotFileParser()
        parser.set_url(robots_url)
        try:
            resp = self.session.get(robots_url, timeout=self.config.timeout)
            if resp.status_code == 200:
                parser.parse(resp.text.splitlines())
                self._robots = parser
                delay = parser.crawl_delay(self.config.user_agent)
                if delay and float(delay) > self.limiter.min_interval:
                    log.info("robots.txt requests a %ss crawl delay; honouring it", delay)
                    self.limiter.min_interval = float(delay)
            else:
                log.info("No robots.txt (HTTP %s); proceeding at configured rate", resp.status_code)
        except requests.RequestException as exc:
            # Fail open but slowly: if we cannot read the rules, be extra gentle.
            log.warning("Could not read robots.txt (%s); doubling crawl delay", exc)
            self.limiter.min_interval *= 2

    def _allowed(self, url: str) -> bool:
        if not self.config.respect_robots:
            return True
        self._load_robots()
        if self._robots is None:
            return True
        return self._robots.can_fetch(self.config.user_agent, url)

    # -- public API --------------------------------------------------------

    def url_for(self, path: str) -> str:
        return urljoin(self.config.base_url, path)

    def get(
        self,
        url: str,
        season: int | None = None,
        ttl: timedelta | None = ...,  # type: ignore[assignment]
        force: bool = False,
    ) -> FetchResult:
        """Return page text, from cache when possible.

        `season` drives freshness: completed seasons are cached permanently,
        the in-progress season expires after a few hours. Pass `ttl` directly
        to override, or `force=True` to bypass the cache entirely.
        """
        url = self.url_for(url)
        if ttl is ...:
            ttl = self.config.ttl_for_season(season)

        entry = self.cache.read_meta(url)

        if entry and not force and entry.is_fresh(ttl):
            text = self.cache.read_text(url)
            if text is not None:
                log.debug("cache hit  %s (age %s)", url, entry.age())
                return FetchResult(url, text, True, entry.status_code, entry)

        if not self._allowed(url):
            raise FetchError(f"robots.txt disallows fetching {url}")

        return self._fetch(url, entry)

    def get_many(self, urls: list[str], season: int | None = None, **kwargs) -> dict[str, FetchResult]:
        """Sequential batch fetch. Deliberately not parallel -- one polite
        worker is the whole point."""
        results: dict[str, FetchResult] = {}
        for i, url in enumerate(urls, 1):
            try:
                results[url] = self.get(url, season=season, **kwargs)
            except NotFoundError:
                log.warning("404, skipping: %s", url)
            except FetchError as exc:
                log.error("Giving up on %s: %s", url, exc)
            if i % 50 == 0:
                log.info("fetched %s/%s", i, len(urls))
        return results

    # -- internals ---------------------------------------------------------

    def _conditional_headers(self, entry: CacheEntry | None) -> dict:
        """Ask the server 'has this changed?' instead of 'send it again'."""
        headers = {}
        if entry:
            if entry.etag:
                headers["If-None-Match"] = entry.etag
            if entry.last_modified:
                headers["If-Modified-Since"] = entry.last_modified
        return headers

    def _fetch(self, url: str, entry: CacheEntry | None) -> FetchResult:
        headers = self._conditional_headers(entry) if entry else {}
        last_error: str = "unknown"

        for attempt in range(1, self.config.max_retries + 1):
            self.limiter.wait()

            try:
                resp = self.session.get(url, headers=headers, timeout=self.config.timeout)
            except requests.RequestException as exc:
                last_error = str(exc)
                log.warning("attempt %s/%s failed for %s: %s",
                            attempt, self.config.max_retries, url, exc)
                self._sleep_backoff(attempt)
                continue

            if resp.status_code == 200:
                resp.encoding = resp.encoding or "utf-8"
                new_entry = self.cache.write(
                    url,
                    resp.text,
                    status_code=200,
                    etag=resp.headers.get("ETag"),
                    last_modified=resp.headers.get("Last-Modified"),
                )
                log.debug("fetched    %s (%s bytes)", url, len(resp.text))
                return FetchResult(url, resp.text, False, 200, new_entry)

            if resp.status_code == 304 and entry:
                refreshed = self.cache.touch(entry)
                text = self.cache.read_text(url) or ""
                log.debug("unchanged  %s", url)
                return FetchResult(url, text, True, 304, refreshed)

            if resp.status_code == 404:
                raise NotFoundError(f"404 Not Found: {url}")

            if resp.status_code in RETRYABLE_STATUS:
                last_error = f"HTTP {resp.status_code}"
                self._sleep_backoff(attempt, resp.headers.get("Retry-After"))
                continue

            raise FetchError(f"HTTP {resp.status_code} for {url}")

        # Out of retries. A stale cached copy beats no data at all.
        if entry:
            text = self.cache.read_text(url)
            if text is not None:
                log.warning("Serving stale cache for %s after failures (%s)", url, last_error)
                return FetchResult(url, text, True, entry.status_code, entry)

        raise FetchError(f"Failed after {self.config.max_retries} attempts ({last_error}): {url}")

    def _sleep_backoff(self, attempt: int, retry_after: str | None = None) -> None:
        if retry_after:
            try:
                delay = min(float(retry_after), self.config.backoff_cap)
                log.info("Server asked for %ss; waiting", delay)
                time.sleep(delay)
                return
            except ValueError:
                pass  # Retry-After can be an HTTP date; fall through.

        delay = min(self.config.backoff_base ** attempt, self.config.backoff_cap)
        delay += random.uniform(0, delay * 0.25)
        log.info("Backing off %.1fs", delay)
        time.sleep(delay)
