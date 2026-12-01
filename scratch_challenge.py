"""Find the pre-1954 challenge deciders.

Eight seasons credit the wrong premier, and every one of them is a season
where the minor premier lost the final and then won under the Right of
Challenge (1926-1953). The derivation reads the final and never sees the
challenge, so the question is where those matches went.

The suspicion: they were classified as `match_type = 'challenge'` and sent
to fct_match_other, which the premiership derivation does not look at. That
rule was added for "Grand Final Chall." on the understanding it meant an
exhibition match. If these are the Right of Challenge deciders instead, it
is excluding the most important match of eight seasons.

Run from the project root:

    python scratch_challenge.py
"""

from __future__ import annotations

import duckdb
import pandas as pd

from nrl.config import SILVER_DIR

pd.set_option("display.width", 240)
pd.set_option("display.max_rows", 300)
pd.set_option("display.max_colwidth", 40)

# The eight seasons where the derived premier disagrees with the record.
CONTESTED = (1910, 1930, 1932, 1942, 1943, 1948, 1951, 1952)


def main() -> None:
    con = duckdb.connect(":memory:")
    for name in ("fct_match", "fct_match_other", "dim_club", "dim_venue"):
        path = (SILVER_DIR / f"{name}.parquet").as_posix()
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{path}')")

    print("=== everything in fct_match_other, by label ===")
    print(con.execute("""
        SELECT round_label, match_type, count(*) AS matches,
               min(season) AS first_season, max(season) AS last_season
        FROM fct_match_other
        GROUP BY 1, 2 ORDER BY first_season, matches DESC
    """).df().to_string(index=False))

    print("\n=== fct_match_other before 1954 -- every row ===")
    print(con.execute("""
        SELECT o.season, o.match_date, o.round_label, o.match_type,
               h.short_name AS home, o.home_score,
               a.short_name AS away, o.away_score
        FROM fct_match_other o
        LEFT JOIN dim_club h ON h.club_id = o.home_club_id
        LEFT JOIN dim_club a ON a.club_id = o.away_club_id
        WHERE o.season < 1954
        ORDER BY o.season, o.match_date
    """).df().to_string(index=False))

    print("\n=== every finals match of the eight contested seasons ===")
    seasons = ", ".join(str(s) for s in CONTESTED)
    print(con.execute(f"""
        SELECT season, match_date, round_label, finals_stage, 'premiership' AS tbl,
               h.short_name AS home, home_score,
               a.short_name AS away, away_score, v.venue_name
        FROM fct_match m
        LEFT JOIN dim_club h ON h.club_id = m.home_club_id
        LEFT JOIN dim_club a ON a.club_id = m.away_club_id
        LEFT JOIN dim_venue v ON v.venue_id = m.venue_id
        WHERE season IN ({seasons}) AND is_finals
        UNION ALL
        SELECT season, match_date, round_label, NULL, 'other',
               h.short_name, home_score, a.short_name, away_score, v.venue_name
        FROM fct_match_other m
        LEFT JOIN dim_club h ON h.club_id = m.home_club_id
        LEFT JOIN dim_club a ON a.club_id = m.away_club_id
        LEFT JOIN dim_venue v ON v.venue_id = m.venue_id
        WHERE season IN ({seasons})
        ORDER BY season, match_date
    """).df().to_string(index=False))

    # 1930 is the one season whose decider is independently confirmed:
    # Western Suburbs beat St George 27-2 on 4 October 1930. If that match is
    # anywhere in the warehouse, this finds it and names the table.
    print("\n=== the confirmed 1930 decider: Wests 27 - 2 St George ===")
    print(con.execute("""
        SELECT 'fct_match' AS tbl, season, match_date, round_label,
               finals_stage, home_score, away_score
        FROM fct_match
        WHERE season = 1930 AND greatest(home_score, away_score) = 27
                            AND least(home_score, away_score) = 2
        UNION ALL
        SELECT 'fct_match_other', season, match_date, round_label,
               match_type, home_score, away_score
        FROM fct_match_other
        WHERE season = 1930 AND greatest(home_score, away_score) = 27
                            AND least(home_score, away_score) = 2
    """).df().to_string(index=False))

    print("\n=== how many premiership finals each pre-1954 season has ===")
    print(con.execute("""
        SELECT season,
               count(*) FILTER (WHERE finals_stage = 'final')       AS finals,
               count(*) FILTER (WHERE finals_stage = 'grand_final') AS grand_finals,
               count(*) FILTER (WHERE finals_stage = 'semi_final')  AS semis,
               count(*) FILTER (WHERE finals_stage = 'playoff')     AS playoffs,
               count(*)                                            AS all_finals
        FROM fct_match
        WHERE season < 1954 AND is_finals
        GROUP BY 1 ORDER BY 1
    """).df().to_string(index=False))

    # A label that reached `playoff` may be a ladder tie-break or may be a
    # decider; 24 of them spread over eighty years is too mixed to assume.
    print("\n=== every 'playoff' match ever ===")
    print(con.execute("""
        SELECT season, match_date, round_label,
               h.short_name AS home, home_score,
               a.short_name AS away, away_score, v.venue_name
        FROM fct_match m
        LEFT JOIN dim_club h ON h.club_id = m.home_club_id
        LEFT JOIN dim_club a ON a.club_id = m.away_club_id
        LEFT JOIN dim_venue v ON v.venue_id = m.venue_id
        WHERE finals_stage = 'playoff'
        ORDER BY season
    """).df().to_string(index=False))

    con.close()


if __name__ == "__main__":
    main()
