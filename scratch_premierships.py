"""Check the honour roll against history before anything is built on it.

The derivation is only as good as the finals labels underneath it, and the
failure mode is quiet: a season whose decider is labelled something the
classifier does not recognise silently falls through to the minor premier,
and the table still looks plausible. So this prints the roll beside the
counts the game actually records, and flags every season worth a human look.

Run from the project root:

    python scratch_premierships.py
"""

from __future__ import annotations

import pandas as pd

from nrl import queries as q
from nrl.config import SILVER_DIR

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 200)

# All-time premierships as the game records them, for the clubs where the
# count is unambiguous. Hand-entered from the published honour roll, so it is
# the check and not the source: a mismatch means either the derivation is
# wrong or this dict is, and both are worth knowing.
KNOWN = {
    # Every club with a premiership, so the dict is a full reconciliation
    # rather than a spot check. Totals include 2026.
    "south-sydney": 21,
    "eastern-suburbs": 16,       # the Roosters' club_id is their original name
    "st-george": 15,            # St George proper, before the joint venture
    "balmain": 11,
    "canterbury-bankstown": 8,
    "manly-warringah": 8,
    "brisbane": 7,              # incl. 1997 Super League
    "penrith": 6,
    "melbourne": 4,             # 1999, 2012, 2017, 2020 -- 2007/09 stripped
    "parramatta": 4,
    "western-suburbs": 4,
    "canberra": 3,
    "newtown": 3,
    "newcastle-knights": 2,     # incl. 1997 ARL
    "north-sydney": 2,
    "cronulla": 1,
    "north-queensland": 1,
    "st-george-illawarra": 1,
    "wests-tigers": 1,
    "glebe": 0,                 # minor premiers 1912, never premiers
}


def main() -> None:
    con = q.connect(SILVER_DIR)

    roll = q.honour_roll(con)
    print("=== honour roll (club of the day, no roll-up) ===")
    print(roll[roll["grand_finals_won"].gt(0)
               | roll["minor_premierships"].gt(0)][
        ["club_id", "club_name", "premierships", "grand_finals_won",
         "titles_stripped", "minor_premierships", "first_title", "last_title"]
    ].to_string(index=False))

    print("\n=== rolled up to the inheriting club ===")
    rolled = q.honour_roll(con, roll_up=True)
    print(rolled[rolled["premierships"].gt(0)][
        ["club_id", "club_name", "premierships", "grand_finals_won",
         "titles_stripped"]].to_string(index=False))

    print("\n=== against the published honour roll ===")
    checks = []
    for club_id, expected in KNOWN.items():
        row = roll[roll["club_id"].eq(club_id)]
        if row.empty:
            checks.append({"club_id": club_id, "expected": expected,
                           "derived": None, "delta": None,
                           "ok": "<-- NO SUCH club_id, fix this dict"})
            continue
        got = int(row.iloc[0]["premierships"])
        checks.append({"club_id": club_id, "expected": expected,
                       "derived": got, "delta": got - expected,
                       "ok": "" if got == expected else "<-- CHECK"})
    table = pd.DataFrame(checks)
    print(table.to_string(index=False))
    bad = table[table["ok"].ne("")]
    print(f"\n  {len(table) - len(bad)}/{len(table)} clubs reconcile"
          + (f"; {len(bad)} do not" if not bad.empty else ""))

    seasons = q.premierships(con)

    # The arithmetic that has to hold: one title per season played, less the
    # stripped ones. If this balances and every club reconciles, the roll is
    # right rather than merely plausible.
    played = seasons[seasons["status"].ne("not_played")]
    stripped = played[played["status"].eq("stripped")]
    held = int(roll["premierships"].sum())
    expected = len(played) - len(stripped)
    print(f"\n=== totals ===")
    print(f"  seasons in the data      {len(seasons)}")
    print(f"  not yet played           {len(seasons) - len(played)}")
    print(f"  titles stripped          {len(stripped)}")
    print(f"  titles that should exist {expected}")
    print(f"  titles on the roll       {held}   "
          f"{'OK' if held == expected else '<-- MISMATCH'}")

    print("\n=== how each season was decided ===")
    print(seasons.groupby("decided_by").agg(
        seasons=("season", "size"),
        first=("season", "min"),
        last=("season", "max"),
    ).to_string())

    # The quiet failure: no finals series found, so the ladder leader was
    # taken as premier. Legitimate in the early decades and a labelling bug
    # anywhere after them.
    fallback = seasons[seasons["decided_by"].eq("minor_premiership")]
    print(f"\n=== decided on the ladder ({len(fallback)} seasons) ===")
    if not fallback.empty:
        print(fallback[["season", "season_slug", "minor_premier_club_name",
                        "finalist_count"]].to_string(index=False))
        late = fallback[fallback["season"] > 1954]
        if not late.empty:
            print(f"\n  !! {len(late)} of these are after 1954, by which "
                  f"point every season had a finals series -- almost "
                  f"certainly an unrecognised finals label, not a season "
                  f"without finals:")
            print(late[["season", "season_slug"]].to_string(index=False))

    # A season with no premier at all is either a stripped title or a hole.
    missing = seasons[seasons["premier_club_id"].isna()]
    print(f"\n=== seasons with no premiership held ({len(missing)}) ===")
    if not missing.empty:
        print(missing[["season", "season_slug", "status",
                       "derived_premier_club_name", "decided_by"]
                      ].to_string(index=False))

    # Decided by a bare "Final" rather than a grand final. Flagged REVIEW in
    # round_labels.csv because treating one as a decider could credit a club
    # with a premiership it did not win.
    bare = seasons[seasons["decided_by"].eq("final")]
    print(f"\n=== decided by a match labelled 'Final' ({len(bare)}) ===")
    if not bare.empty:
        print(bare[["season", "season_slug", "premier_club_name",
                    "minor_premier_club_name", "premier_was_minor_premier"]
                   ].to_string(index=False))

    print("\n=== 1997: two parallel premierships ===")
    print(seasons[seasons["season"].eq(1997)][
        ["season_slug", "era", "premier_club_name", "decided_by",
         "finalist_count"]].to_string(index=False))

    # Premiers from outside first place: the interesting cases, and a sanity
    # check that the two columns are not accidentally the same thing.
    upsets = seasons[seasons["premier_club_id"].notna()
                     & ~seasons["premier_was_minor_premier"]]
    print(f"\n=== premiers who did not top the ladder: {len(upsets)} of "
          f"{seasons['premier_club_id'].notna().sum()} ===")
    print(upsets[["season", "premier_club_name", "minor_premier_club_name"]
                 ].tail(15).to_string(index=False))

    con.close()


if __name__ == "__main__":
    main()
