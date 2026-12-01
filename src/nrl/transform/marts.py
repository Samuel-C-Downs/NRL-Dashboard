"""Silver tables: parsed matches -> analysis-ready Parquet.

Grain:

    fct_match        one row per match      (15k rows)
    fct_team_match   two rows per match     (30k rows) -- one per team
    dim_club         one row per club
    dim_venue        one row per venue
    dim_season       one row per season

`fct_team_match` is a deliberate duplication. Asking "how many games has
Penrith won" against `fct_match` means checking home and away columns in
every query; against `fct_team_match` it is a GROUP BY. At this size the
extra rows cost nothing.

Non-premiership matches (the 1997 World Club Challenge, one 1908 trial) are
written to their own table rather than dropped. They are real results and
worth showing; they just must not reach ladders or ratings.
"""

from __future__ import annotations

import logging
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd

from ..config import GOLD_DIR, SILVER_DIR, current_season
from .finals import FinalsClassifier, mark_neutral_venues
from .premierships import build_premierships
from .teams import ClubResolver, UnknownSlug

log = logging.getLogger(__name__)

TABLES = ("dim_season", "dim_club", "dim_venue",
          "fct_match", "fct_team_match", "fct_match_other",
          "fct_elo", "fct_elo_season", "dim_home_advantage",
          "fct_attack_defence", "fct_attack_defence_season",
          "fct_score_model", "dim_score_fit", "fct_score_club",
          "dim_premiership")


# ---------------------------------------------------------------------------
# Row-level derivations
# ---------------------------------------------------------------------------


def _result_type(match, future_from: int) -> str:
    """played | scheduled | no_result

    A missing score means different things either side of today: next
    season's fixtures have not happened, while a 1909 blank is a forfeit.
    Collapsing both to null would hide the difference.
    """
    if match.home_score is not None and match.away_score is not None:
        return "played"
    return "scheduled" if match.season >= future_from else "no_result"


def _is_finals(match) -> bool:
    """Finals carry a label but no round number.

    Approximate at the edges -- a handful of early 'Playoff' labels were
    regular-season deciders -- but right for the modern era and good enough
    to separate the finals series on a timeline.
    """
    return match.round_number is None and match.round_label is not None


# ---------------------------------------------------------------------------
# Fact tables
# ---------------------------------------------------------------------------


def build_fct_match(matches, resolver: ClubResolver,
                    future_from: int | None = None) -> pd.DataFrame:
    future_from = future_from or current_season() + 1

    def resolve(slug: str | None) -> str | None:
        """None for an unmapped slug rather than raising.

        Non-premiership fixtures involve clubs that are deliberately absent
        from the mapping table -- the English sides in the 1997 World Club
        Challenge. Premiership slugs are all checked up front in build_all,
        so a None here can only be one of those.
        """
        if not slug:
            return None
        return resolver.slug_map.get(slug)

    rows = []
    for m in matches:
        home_id = resolve(m.home_team_slug)
        away_id = resolve(m.away_team_slug)

        result = _result_type(m, future_from)
        margin = winner = None
        is_draw = False
        if result == "played":
            margin = m.home_score - m.away_score
            is_draw = margin == 0
            winner = None if is_draw else (home_id if margin > 0 else away_id)

        rows.append({
            "match_id": m.match_id,
            "season": m.season,
            "season_slug": m.season_slug,
            "competition_id": m.competition_id,
            "round_label": m.round_label,
            "round_number": m.round_number,
            "is_finals": _is_finals(m),
            "match_date": m.match_date,
            "kickoff": m.kickoff,
            "home_club_id": home_id,
            "away_club_id": away_id,
            # Kept so every row traces back to the page it came from,
            # and so unmapped (non-premiership) clubs are still named.
            "home_team_slug": m.home_team_slug,
            "away_team_slug": m.away_team_slug,
            "home_score": m.home_score,
            "away_score": m.away_score,
            "margin": margin,
            "winner_club_id": winner,
            "is_draw": is_draw,
            "venue_id": m.venue_id,
            "referee_id": m.referee_id,
            "attendance": m.attendance,
            "match_type": m.match_type,
            "result_type": result,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Chronological position within a season. Elo needs a total order, and
    # round numbers do not provide one once finals begin.
    df = df.sort_values(["season", "match_date", "match_id"],
                        na_position="last").reset_index(drop=True)
    df["match_seq"] = df.groupby("season").cumcount() + 1

    # Double-headers: two matches at one venue on one day share a single
    # recorded crowd, so RLP reports the same figure against both. Summing
    # attendance without this flag double-counts them -- the 1999 Round 1
    # pair at Stadium Australia is 104,583 twice.
    key = ["match_date", "venue_id", "attendance"]
    has_crowd = df["attendance"].notna() & df["venue_id"].notna()
    sizes = df[has_crowd].groupby(key, dropna=False)["match_id"].transform("size")
    df["attendance_shared_by"] = 1
    df.loc[has_crowd, "attendance_shared_by"] = sizes
    df["attendance_shared_by"] = df["attendance_shared_by"].astype("Int64")

    # Attendance apportioned across the matches that share it, so SUM() is
    # honest. Use `attendance` for "how many were at this match's venue",
    # `attendance_share` for totals. Splitting an odd crowd rounds each
    # half up, so a shared pair can total one or two more than the figure
    # recorded -- immaterial against six-figure crowds, and preferable to
    # carrying fractional people.
    df["attendance_share"] = (
        df["attendance"] / df["attendance_shared_by"]).round().astype("Int64")

    # Nullable string dtype, so a draw's winner is <NA> rather than NaN
    # and the Parquet column is typed string instead of object.
    for col in ("home_club_id", "away_club_id", "winner_club_id",
                "home_team_slug", "away_team_slug", "season_slug",
                "round_label", "kickoff", "match_type", "result_type"):
        df[col] = df[col].astype("string")

    for col in ("match_id", "season", "venue_id", "referee_id"):
        df[col] = df[col].astype("Int64")
    for col in ("round_number", "home_score", "away_score", "margin",
                "attendance", "competition_id", "match_seq"):
        df[col] = df[col].astype("Int64")

    return df


def build_fct_team_match(fct_match: pd.DataFrame) -> pd.DataFrame:
    """Unpivot to one row per team per match."""
    if fct_match.empty:
        return fct_match

    shared = ["match_id", "season", "season_slug", "round_label",
              "round_number", "is_finals", "finals_stage",
              "finals_stage_order", "is_decider", "round_theme",
              "match_date", "venue_id",
              "is_neutral_venue", "attendance", "attendance_shared_by",
              "attendance_share", "match_type", "result_type", "match_seq"]

    def side(is_home: bool) -> pd.DataFrame:
        me, them = ("home", "away") if is_home else ("away", "home")
        out = fct_match[shared].copy()
        out["club_id"] = fct_match[f"{me}_club_id"]
        out["opponent_club_id"] = fct_match[f"{them}_club_id"]
        out["team_slug"] = fct_match[f"{me}_team_slug"]
        out["is_home"] = is_home
        out["points_for"] = fct_match[f"{me}_score"]
        out["points_against"] = fct_match[f"{them}_score"]
        out["margin"] = out["points_for"] - out["points_against"]
        return out

    df = pd.concat([side(True), side(False)], ignore_index=True)

    played = df["result_type"].eq("played")
    df["result"] = pd.NA
    df.loc[played & (df["margin"] > 0), "result"] = "W"
    df.loc[played & (df["margin"] < 0), "result"] = "L"
    df.loc[played & (df["margin"] == 0), "result"] = "D"

    # Competition points, on the modern 2-1-0 scale. Historical scales
    # differed, so ladders for older eras should recompute rather than
    # trust this column.
    df["competition_points"] = pd.NA
    df.loc[df["result"].eq("W"), "competition_points"] = 2
    df.loc[df["result"].eq("D"), "competition_points"] = 1
    df.loc[df["result"].eq("L"), "competition_points"] = 0
    df["competition_points"] = df["competition_points"].astype("Int64")
    df["result"] = df["result"].astype("string")
    for col in ("club_id", "opponent_club_id", "team_slug"):
        df[col] = df[col].astype("string")

    return df.sort_values(["season", "match_seq", "is_home"],
                          ascending=[True, True, False]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------


def build_dim_club(resolver: ClubResolver, team_match: pd.DataFrame) -> pd.DataFrame:
    prem = team_match[team_match["match_type"].eq("premiership")]
    agg = prem.groupby("club_id").agg(
        first_season=("season", "min"),
        last_season=("season", "max"),
        seasons_played=("season", "nunique"),
        matches=("match_id", "count"),
        wins=("result", lambda s: (s == "W").sum()),
        draws=("result", lambda s: (s == "D").sum()),
        losses=("result", lambda s: (s == "L").sum()),
    )

    rows = []
    for club_id, club in sorted(resolver.clubs.items()):
        stats = agg.loc[club_id].to_dict() if club_id in agg.index else {}
        rows.append({
            "club_id": club_id,
            "club_name": club.club_name,
            "short_name": club.short_name,
            "status": club.status,
            "heritage_club_id": resolver.heritage_id(club_id),
            "slugs": "|".join(resolver.slugs_for(club_id)),
            "slug_count": len(resolver.slugs_for(club_id)),
            "first_season": stats.get("first_season"),
            "last_season": stats.get("last_season"),
            "seasons_played": stats.get("seasons_played", 0),
            "matches": stats.get("matches", 0),
            "wins": stats.get("wins", 0),
            "draws": stats.get("draws", 0),
            "losses": stats.get("losses", 0),
            "lineage_note": club.lineage_note,
        })

    df = pd.DataFrame(rows)
    for col in ("first_season", "last_season", "seasons_played", "matches",
                "wins", "draws", "losses"):
        df[col] = df[col].astype("Int64")
    return df


def build_dim_venue(matches) -> pd.DataFrame:
    """Venues keyed on RLP's stable numeric id.

    Names vary across eras for the same ground (sponsorship, rebuilds), so
    the most frequent name is canonical and the rest are kept for search.
    """
    seen: dict[int, dict] = {}
    for m in matches:
        if m.venue_id is None:
            continue
        v = seen.setdefault(m.venue_id, {
            "venue_id": m.venue_id, "names": Counter(),
            "first_year": m.season, "last_year": m.season,
            "matches": 0, "attendance_sum": 0, "attendance_n": 0,
        })
        if m.venue_name:
            v["names"][m.venue_name] += 1
        v["first_year"] = min(v["first_year"], m.season)
        v["last_year"] = max(v["last_year"], m.season)
        v["matches"] += 1
        if m.attendance:
            v["attendance_sum"] += m.attendance
            v["attendance_n"] += 1

    rows = []
    for v in seen.values():
        rows.append({
            "venue_id": v["venue_id"],
            "venue_name": v["names"].most_common(1)[0][0] if v["names"] else None,
            "name_variants": "|".join(sorted(v["names"])),
            "first_year": v["first_year"],
            "last_year": v["last_year"],
            "matches": v["matches"],
            "mean_attendance": round(v["attendance_sum"] / v["attendance_n"])
            if v["attendance_n"] else None,
        })

    df = pd.DataFrame(rows).sort_values("matches", ascending=False)
    for col in ("venue_id", "first_year", "last_year", "matches",
                "mean_attendance"):
        df[col] = df[col].astype("Int64")
    return df.reset_index(drop=True)


def build_dim_season(fct_match: pd.DataFrame, season_refs: dict) -> pd.DataFrame:
    prem = fct_match[fct_match["match_type"].eq("premiership")]
    rows = []
    for slug, ref in sorted(season_refs.items(), key=lambda kv: kv[1].year):
        sub = prem[prem["season_slug"].eq(slug)]
        clubs = pd.concat([sub["home_club_id"], sub["away_club_id"]]).dropna()
        rows.append({
            "season_slug": slug,
            "year": ref.year,
            "era": ref.prefix,
            "title": ref.title,
            "matches": len(sub),
            "clubs": clubs.nunique(),
            "rounds": int(sub["round_number"].max())
            if sub["round_number"].notna().any() else None,
            "finals_matches": int(sub["is_finals"].sum()),
            "neutral_venue_matches": int(sub["is_neutral_venue"].sum())
            if "is_neutral_venue" in sub.columns else None,
            "first_date": sub["match_date"].min() if len(sub) else None,
            "last_date": sub["match_date"].max() if len(sub) else None,
            # Apportioned, so double-headers are not counted twice.
            "total_attendance": int(sub["attendance_share"].sum())
            if sub["attendance_share"].notna().any() else None,
        })

    df = pd.DataFrame(rows)
    # A year with more than one premiership: the 1997 ARL / Super League split.
    counts = df["year"].value_counts()
    df["is_split_season"] = df["year"].map(counts).gt(1)
    for col in ("year", "matches", "clubs", "rounds", "finals_matches",
                "neutral_venue_matches", "total_attendance"):
        df[col] = df[col].astype("Int64")
    return df


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def build_all(matches, resolver: ClubResolver, season_refs: dict,
              future_from: int | None = None,
              finals: FinalsClassifier | None = None
              ) -> dict[str, pd.DataFrame]:
    """Build every silver table. Fails before writing if a slug is unmapped."""
    # Only premiership clubs must be mapped. Exhibition opponents (the
    # English sides in the 1997 World Club Challenge) are intentionally
    # absent from the mapping table and keep their slug instead.
    prem = [m for m in matches if m.match_type == "premiership"]
    slugs = ({m.home_team_slug for m in prem} | {m.away_team_slug for m in prem})
    unmapped = resolver.unmapped(slugs)
    if unmapped:
        raise UnknownSlug(
            f"{len(unmapped)} unmapped premiership slug(s); refusing to build "
            f"tables that would silently drop their matches: {unmapped}"
        )

    all_matches = build_fct_match(matches, resolver, future_from)

    # Finals stages, then neutral venues -- in that order, because a grand
    # final counts as neutral regardless of where the home club usually
    # plays, and that needs the stage to be known first.
    classifier = finals or FinalsClassifier.load()
    all_matches = classifier.annotate(all_matches)
    all_matches = mark_neutral_venues(all_matches)
    premiership = all_matches[all_matches["match_type"].eq("premiership")]
    other = all_matches[~all_matches["match_type"].eq("premiership")]

    team_match = build_fct_team_match(premiership.reset_index(drop=True))

    fct_match = premiership.reset_index(drop=True)
    return {
        "fct_match": fct_match,
        "fct_match_other": other.reset_index(drop=True),
        "fct_team_match": team_match,
        "dim_club": build_dim_club(resolver, team_match),
        "dim_venue": build_dim_venue(matches),
        "dim_season": build_dim_season(all_matches, season_refs),
        # The honour roll is not the same as the grand final results: a
        # stripped title is a match won and a premiership not held.
        "dim_premiership": build_premierships(
            fct_match, team_match, season_refs),
    }


def write_parquet(tables: dict[str, pd.DataFrame],
                  out_dir: Path | None = None) -> list[Path]:
    out_dir = out_dir or SILVER_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, df in tables.items():
        path = out_dir / f"{name}.parquet"
        df.to_parquet(path, index=False)
        written.append(path)
        log.info("%s: %s rows -> %s", name, f"{len(df):,}", path.name)
    return written


def build_duckdb(parquet_dir: Path | None = None,
                 db_path: Path | None = None) -> Path:
    """A DuckDB file with a view over each Parquet table.

    Views rather than copies: the Parquet files stay the source of truth,
    and the database is a convenience for querying them together.
    """
    import duckdb

    parquet_dir = parquet_dir or SILVER_DIR
    db_path = db_path or (GOLD_DIR / "nrl.duckdb")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    for name in TABLES:
        path = parquet_dir / f"{name}.parquet"
        if path.exists():
            con.execute(
                f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{path.as_posix()}')")
    con.close()
    return db_path
