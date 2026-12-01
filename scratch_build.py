"""Scratch: build the silver tables from every cached season.

    python scratch_build.py

Parses all 121 seasons from the bronze cache, resolves clubs, writes
data/silver/*.parquet and data/gold/nrl.duckdb, then prints a few queries
as a sanity check. Reads from cache, so no network unless a page is missing.
"""

import logging

from nrl.config import GOLD_DIR, SILVER_DIR, current_season
from nrl.fetch import RLPClient, load_manifest
from nrl.parse import parse_season_results
from nrl.transform import ClubResolver, build_all, build_duckdb, write_parquet
from nrl.validate import report, run_match_checks

logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")


def main() -> None:
    client = RLPClient()
    season_refs = load_manifest()

    matches = []
    for ref in sorted(season_refs.values(), key=lambda s: s.year):
        page = client.get(ref.results_path, season=ref.year)
        matches += parse_season_results(page.text, ref.year, ref.slug)
    print(f"parsed {len(matches):,} matches from {len(season_refs)} seasons")

    resolver = ClubResolver.load()
    print(f"resolver: {resolver.summary()}")

    tables = build_all(matches, resolver, season_refs)
    print("\n--- tables ---")
    for name, df in tables.items():
        print(f"  {name:<18} {len(df):>7,} rows x {len(df.columns)} cols")

    write_parquet(tables, SILVER_DIR)
    db = build_duckdb(SILVER_DIR, GOLD_DIR / "nrl.duckdb")
    size = sum(p.stat().st_size for p in SILVER_DIR.glob("*.parquet"))
    print(f"\nwrote {SILVER_DIR}  ({size / 1_000_000:.1f} MB)")
    print(f"wrote {db}")

    print("\n--- validation ---")
    print(report(run_match_checks(matches, future_from=current_season() + 1)))

    import duckdb
    con = duckdb.connect(str(db))

    print("\n--- most premiership wins, all time ---")
    print(con.execute("""
        SELECT c.club_name, count(*) FILTER (WHERE t.result = 'W') AS wins,
               count(*) FILTER (WHERE t.result IS NOT NULL) AS played,
               round(100.0 * count(*) FILTER (WHERE t.result = 'W')
                     / nullif(count(*) FILTER (WHERE t.result IS NOT NULL), 0), 1) AS win_pct
        FROM fct_team_match t JOIN dim_club c USING (club_id)
        GROUP BY 1 ORDER BY wins DESC LIMIT 10
    """).df().to_string(index=False))

    print("\n--- home advantage by decade ---")
    print(con.execute("""
        -- // floors. CAST(season/10 AS INTEGER) ROUNDS, which silently
        -- shifted every bucket: 2027 landed in 2030.
        SELECT (season // 10) * 10 AS decade,
               count(*) AS matches,
               round(100.0 * count(*) FILTER (WHERE margin > 0) / count(*), 1) AS home_win_pct,
               round(100.0 * count(*) FILTER (WHERE is_draw) / count(*), 1) AS draw_pct,
               round(avg(margin), 2) AS avg_home_margin
        FROM fct_match WHERE result_type = 'played'
        GROUP BY 1 ORDER BY 1
    """).df().to_string(index=False))

    print("\n--- finals stages ---")
    print(con.execute("""
        SELECT finals_stage, count(*) AS matches,
               min(season) AS first_season, max(season) AS last_season,
               count(*) FILTER (WHERE is_neutral_venue) AS at_neutral_venue
        FROM fct_match
        WHERE finals_stage IS NOT NULL AND finals_stage <> 'regular'
        GROUP BY 1 ORDER BY min(finals_stage_order)
    """).df().to_string(index=False))

    print("\n--- grand finals per club (top 10) ---")
    print(con.execute("""
        SELECT c.club_name,
               count(*) AS grand_finals,
               count(*) FILTER (WHERE m.winner_club_id = c.club_id) AS won
        FROM fct_match m
        JOIN dim_club c
          ON c.club_id IN (m.home_club_id, m.away_club_id)
        WHERE m.finals_stage = 'grand_final'
        GROUP BY 1 ORDER BY won DESC, grand_finals DESC LIMIT 10
    """).df().to_string(index=False))

    print("\n--- neutral-venue share by decade ---")
    print(con.execute("""
        -- // floors. CAST(season/10 AS INTEGER) ROUNDS, which silently
        -- shifted every bucket: 2027 landed in 2030.
        SELECT (season // 10) * 10 AS decade,
               count(*) AS matches,
               round(100.0 * count(*) FILTER (WHERE is_neutral_venue)
                     / count(*), 1) AS neutral_pct
        FROM fct_match GROUP BY 1 ORDER BY 1
    """).df().to_string(index=False))

    print("\n--- biggest crowds (shared_by > 1 means a double-header) ---")
    print(con.execute("""
        SELECT m.season, m.round_label, h.short_name AS home, a.short_name AS away,
               m.attendance, m.attendance_shared_by AS shared_by, v.venue_name
        FROM fct_match m
        JOIN dim_club h ON h.club_id = m.home_club_id
        JOIN dim_club a ON a.club_id = m.away_club_id
        LEFT JOIN dim_venue v USING (venue_id)
        WHERE m.attendance IS NOT NULL
        ORDER BY m.attendance DESC, m.match_id LIMIT 8
    """).df().to_string(index=False))

    print("\n--- heritage roll-up: the Dragons with and without St George ---")
    print(con.execute("""
        SELECT c.club_name AS attributed_to,
               count(*) FILTER (WHERE t.result = 'W') AS wins,
               count(*) FILTER (WHERE t.result IS NOT NULL) AS played
        FROM fct_team_match t JOIN dim_club c USING (club_id)
        WHERE c.heritage_club_id = 'st-george-illawarra'
        GROUP BY 1
        UNION ALL
        SELECT 'ROLLED UP: Dragons incl. predecessors',
               count(*) FILTER (WHERE t.result = 'W'),
               count(*) FILTER (WHERE t.result IS NOT NULL)
        FROM fct_team_match t JOIN dim_club c USING (club_id)
        WHERE c.heritage_club_id = 'st-george-illawarra'
    """).df().to_string(index=False))

    print("\n--- double-headers found ---")
    print(con.execute("""
        SELECT count(*) AS matches_sharing_a_crowd,
               count(DISTINCT match_date) AS days
        FROM fct_match WHERE attendance_shared_by > 1
    """).df().to_string(index=False))

    con.close()


if __name__ == "__main__":
    main()
