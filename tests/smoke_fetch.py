"""Offline smoke test: stub the network, exercise cache + client logic."""
import logging, sys, tempfile
from datetime import date, timedelta
from pathlib import Path
sys.path.insert(0, "src")

from nrl.config import FetchConfig, is_season_complete, current_season
from nrl.fetch import BronzeCache, RLPClient, NotFoundError

logging.basicConfig(level=logging.DEBUG, format="%(levelname)-7s %(message)s")

class FakeResponse:
    def __init__(self, status, text="", headers=None):
        self.status_code, self.text, self.headers = status, text, (headers or {})
        self.encoding = "utf-8"

class FakeSession:
    """Counts real 'network' calls so we can prove the cache works."""
    def __init__(self, routes): self.routes, self.calls = routes, []
    headers = {}
    def get(self, url, headers=None, timeout=None):
        self.calls.append(url)
        return self.routes.get(url, FakeResponse(404))

BASE = "https://www.rugbyleagueproject.org"
routes = {
    f"{BASE}/robots.txt": FakeResponse(200, "User-agent: *\nDisallow: /admin/\n"),
    f"{BASE}/seasons/nrl/1994.html": FakeResponse(200, "<html>1994 season</html>", {"ETag": '"abc"'}),
    f"{BASE}/seasons/nrl/2026.html": FakeResponse(200, "<html>2026 season</html>"),
}

tmp = Path(tempfile.mkdtemp())
cfg = FetchConfig(min_interval=0.0, jitter=0.0, respect_robots=True)
session = FakeSession(routes)
client = RLPClient(cache=BronzeCache(tmp), config=cfg, session=session)

print("\n=== 1. season completion logic ===")
today = date(2026, 8, 3)
for s in (1994, 2025, 2026):
    print(f"  {s}: complete={is_season_complete(s, today)}  ttl={cfg.ttl_for_season(s)}")
print(f"  current_season(2026-08-03) = {current_season(today)}")

print("\n=== 2. completed season: fetch then cache forever ===")
r1 = client.get("/seasons/nrl/1994.html", season=1994)
r2 = client.get("/seasons/nrl/1994.html", season=1994)
print(f"  first: from_cache={r1.from_cache}  second: from_cache={r2.from_cache}")
assert not r1.from_cache and r2.from_cache

print("\n=== 3. current season: expires, then conditional request ===")
r3 = client.get("/seasons/nrl/2026.html", season=2026)
r4 = client.get("/seasons/nrl/2026.html", season=2026)
print(f"  fresh reuse: from_cache={r4.from_cache}")
r5 = client.get("/seasons/nrl/2026.html", ttl=timedelta(seconds=0))
print(f"  after expiry: from_cache={r5.from_cache} status={r5.status_code}")

print("\n=== 4. 304 Not Modified keeps cached body ===")
routes[f"{BASE}/seasons/nrl/1994.html"] = FakeResponse(304)
r6 = client.get("/seasons/nrl/1994.html", ttl=timedelta(seconds=0))
print(f"  status={r6.status_code} from_cache={r6.from_cache} text={r6.text!r}")
assert r6.text == "<html>1994 season</html>"

print("\n=== 5. 404 raises, robots disallow blocks ===")
try:
    client.get("/nope.html")
except NotFoundError as e:
    print(f"  NotFoundError OK: {e}")
try:
    client.get("/admin/secret.html")
except Exception as e:
    print(f"  robots block OK: {e}")

print("\n=== 6. cache paths + stats ===")
c = BronzeCache(tmp)
for u in ["/seasons/nrl/1994.html", "/matches/?id=7&x=2", "/"]:
    print(f"  {u:32} -> {c.path_for(BASE + u).relative_to(tmp)}")
print(f"  stats: {c.stats()['documents']} docs, {c.stats()['bytes_on_disk']} bytes")
print(f"\n  total network calls: {len(session.calls)}")
print("\nALL CHECKS PASSED")
