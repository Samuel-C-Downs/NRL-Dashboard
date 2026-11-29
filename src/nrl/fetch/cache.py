"""Bronze layer: raw HTML on disk, keyed by URL.

Design rules:

* Every successful response is written here before anything parses it.
* Nothing in the parse or build stages ever touches the network -- they read
  from this cache, which makes re-parsing free and iteration fast.
* Each payload gets a sidecar `.meta.json` holding fetch time and validator
  headers (ETag / Last-Modified) so the client can make conditional requests.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import re
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class CacheEntry:
    """Metadata about one cached response."""

    url: str
    path: Path
    fetched_at: datetime
    status_code: int
    etag: str | None = None
    last_modified: str | None = None

    def age(self, now: datetime | None = None) -> timedelta:
        return (now or _utcnow()) - self.fetched_at

    def is_fresh(self, ttl: timedelta | None, now: datetime | None = None) -> bool:
        """A `ttl` of None means the entry never expires."""
        if ttl is None:
            return True
        return self.age(now) < ttl

    def to_dict(self) -> dict:
        return {
            "url": self.url,
            "fetched_at": self.fetched_at.isoformat(),
            "status_code": self.status_code,
            "etag": self.etag,
            "last_modified": self.last_modified,
        }

    @classmethod
    def from_dict(cls, data: dict, path: Path) -> "CacheEntry":
        return cls(
            url=data["url"],
            path=path,
            fetched_at=datetime.fromisoformat(data["fetched_at"]),
            status_code=data.get("status_code", 200),
            etag=data.get("etag"),
            last_modified=data.get("last_modified"),
        )


class BronzeCache:
    """Content-addressed-ish store that mirrors the site's URL structure.

    Paths stay human-readable on purpose -- when a parser misbehaves you want
    to be able to find the offending file by eye.
    """

    def __init__(self, root: Path):
        self.root = Path(root)

    # -- path mapping ------------------------------------------------------

    def path_for(self, url: str) -> Path:
        parsed = urlsplit(url)
        parts = [p for p in parsed.path.split("/") if p] or ["_index"]
        parts = [_UNSAFE.sub("_", p) for p in parts]

        name = parts[-1]
        for suffix in (".html", ".htm", ".json"):
            if name.lower().endswith(suffix):
                name = name[: -len(suffix)]
                break

        # Query strings would collide otherwise; hash them into the filename.
        if parsed.query:
            digest = hashlib.sha1(parsed.query.encode()).hexdigest()[:8]
            name = f"{name}__q{digest}"

        return self.root.joinpath(*parts[:-1], f"{name}.html.gz")

    @staticmethod
    def meta_path_for(payload_path: Path) -> Path:
        return payload_path.with_suffix(payload_path.suffix + ".meta.json")

    # -- reads -------------------------------------------------------------

    def read_meta(self, url: str) -> CacheEntry | None:
        path = self.path_for(url)
        meta_path = self.meta_path_for(path)
        if not (path.exists() and meta_path.exists()):
            return None
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            return CacheEntry.from_dict(data, path)
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            # Corrupt sidecar: treat as a miss rather than crashing the crawl.
            log.warning("Discarding unreadable cache metadata %s (%s)", meta_path, exc)
            return None

    def read_text(self, url: str) -> str | None:
        path = self.path_for(url)
        if not path.exists():
            return None
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return fh.read()

    def exists(self, url: str) -> bool:
        return self.read_meta(url) is not None

    # -- writes ------------------------------------------------------------

    def write(
        self,
        url: str,
        text: str,
        status_code: int = 200,
        etag: str | None = None,
        last_modified: str | None = None,
    ) -> CacheEntry:
        path = self.path_for(url)
        path.parent.mkdir(parents=True, exist_ok=True)

        entry = CacheEntry(
            url=url,
            path=path,
            fetched_at=_utcnow(),
            status_code=status_code,
            etag=etag,
            last_modified=last_modified,
        )

        # Write to temp files and rename, so an interrupted run never leaves a
        # half-written page that the parser will happily accept.
        tmp_payload = path.with_suffix(path.suffix + ".tmp")
        with gzip.open(tmp_payload, "wt", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_payload, path)

        meta_path = self.meta_path_for(path)
        tmp_meta = meta_path.with_suffix(meta_path.suffix + ".tmp")
        tmp_meta.write_text(json.dumps(entry.to_dict(), indent=2), encoding="utf-8")
        os.replace(tmp_meta, meta_path)

        return entry

    def touch(self, entry: CacheEntry) -> CacheEntry:
        """Reset the freshness clock without rewriting the payload.

        Used on a 304 Not Modified: the server confirmed our copy is current,
        so there is no reason to re-download or re-parse it.
        """
        refreshed = CacheEntry(
            url=entry.url,
            path=entry.path,
            fetched_at=_utcnow(),
            status_code=entry.status_code,
            etag=entry.etag,
            last_modified=entry.last_modified,
        )
        meta_path = self.meta_path_for(entry.path)
        meta_path.write_text(json.dumps(refreshed.to_dict(), indent=2), encoding="utf-8")
        return refreshed

    # -- housekeeping ------------------------------------------------------

    def stats(self) -> dict:
        """Rough inventory -- handy in logs and CI summaries."""
        files = list(self.root.rglob("*.html.gz"))
        return {
            "documents": len(files),
            "bytes_on_disk": sum(f.stat().st_size for f in files),
            "root": str(self.root),
        }
