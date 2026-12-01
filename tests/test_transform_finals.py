"""Finals stage and neutral-venue tests.

Run against the project's real round_labels.csv, so an edit to the curated
table that breaks an assumption shows up here.
"""

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from nrl.transform import FinalsClassifier, UnknownRoundLabel, mark_neutral_venues
from nrl.transform.finals import home_grounds, neutral_venue_summary

REF = Path("reference")


@pytest.fixture(scope="module")
def fc():
    return FinalsClassifier.load(REF)


def matches(rows):
    df = pd.DataFrame(rows)
    df["match_type"] = df.get("match_type", "premiership")
    if "match_type" not in df:
        df["match_type"] = "premiership"
    return df


def row(mid, season, home, away, venue, label="Round 1", mt="premiership"):
    return {"match_id": mid, "season": season, "home_club_id": home,
            "away_club_id": away, "venue_id": venue, "round_label": label,
            "match_type": mt, "match_date": dt.date(season, 3, 1)}


# --- label classification -------------------------------------------------


def test_regular_season_rounds_have_no_stage(fc):
    for label in ("Round 1", "Round 9", "Round 27"):
        assert fc.stage_of(label) is None
        assert fc.is_regular_season(label)


def test_grand_final_and_its_replay_share_a_stage(fc):
    """A drawn grand final was replayed; both are grand finals.

    'Grand Final Chall.' is a stage of its own, not a grand final: it was
    the Right of Challenge decider played after the final."""
    for label in ("Grand Final", "Grand Final Rep."):
        assert fc.stage_of(label).stage == "grand_final"


def test_plural_semi_final_normalises(fc):
    """'Semi Final' and 'Semi Finals' both appear in the source."""
    assert fc.stage_of("Semi Final").stage == fc.stage_of("Semi Finals").stage


def test_era_specific_labels_map_to_common_stages(fc):
    """McIntyre-era and modern week-one labels should land together."""
    assert fc.stage_of("Minor Prelim Semi").stage == "qualifying"
    assert fc.stage_of("Qualif Final").stage == "qualifying"
    assert fc.stage_of("Elim Final").stage == "elimination"


def test_stages_order_toward_the_grand_final(fc):
    order = [fc.stage_of(l).stage_order for l in
             ("Playoff", "Qualif Final", "Semi Final", "Prelim Final",
              "Grand Final")]
    assert order == sorted(order)
    assert order[-1] == max(order)


def test_unmapped_label_raises(fc):
    with pytest.raises(UnknownRoundLabel):
        fc.stage_of("Super Ultra Final 2099")


def test_unmapped_reports_only_finals_labels(fc):
    assert fc.unmapped(["Round 3", "Grand Final", "Mystery Final"]) == \
        ["Mystery Final"]


def test_every_mapped_label_has_a_stage(fc):
    assert all(s.stage for s in fc.stages.values())


# --- annotation -----------------------------------------------------------


def test_annotate_adds_columns(fc):
    df = matches([row(1, 2025, "penrith", "cronulla", 1),
                  row(2, 2025, "melbourne", "brisbane", 2, "Grand Final")])
    out = fc.annotate(df)
    assert out.loc[0, "finals_stage"] == "regular"
    assert out.loc[1, "finals_stage"] == "grand_final"
    assert bool(out.loc[1, "is_decider"])
    assert not bool(out.loc[0, "is_decider"])


def test_annotate_skips_non_premiership(fc):
    """World Club Challenge labels must not become premiership finals."""
    df = matches([row(1, 1997, "brisbane", None, 13,
                      "World Club Challenge- Grand Final",
                      mt="world_club_challenge")])
    out = fc.annotate(df)
    assert pd.isna(out.loc[0, "finals_stage"])
    assert not bool(out.loc[0, "is_decider"])


def test_annotate_refuses_on_unmapped_label(fc):
    df = matches([row(1, 2025, "penrith", "cronulla", 1, "Mystery Final")])
    with pytest.raises(UnknownRoundLabel):
        fc.annotate(df)


# --- home grounds and neutral venues --------------------------------------


def test_home_ground_needs_more_than_one_match():
    df = matches([row(1, 2025, "penrith", "cronulla", 10),
                  row(2, 2025, "penrith", "melbourne", 10),
                  row(3, 2025, "penrith", "brisbane", 99)])   # one-off
    grounds = home_grounds(df)
    assert (2025, "penrith", 10) in grounds
    assert (2025, "penrith", 99) not in grounds


def test_one_off_venue_is_neutral():
    df = matches([row(1, 2025, "penrith", "cronulla", 10),
                  row(2, 2025, "penrith", "melbourne", 10),
                  row(3, 2025, "penrith", "brisbane", 99)])
    out = mark_neutral_venues(df)
    assert not bool(out.loc[0, "is_neutral_venue"])
    assert bool(out.loc[2, "is_neutral_venue"])


def test_secondary_home_ground_is_not_neutral():
    """Clubs with two grounds are still at home at both."""
    df = matches([row(i, 2025, "souths", "cronulla", 10 if i < 3 else 20)
                  for i in range(1, 7)])
    out = mark_neutral_venues(df)
    assert not out["is_neutral_venue"].any()


def test_grand_final_is_neutral_even_at_a_home_ground(fc):
    """The venue is set by the competition, not earned."""
    rows = [row(i, 1999, "dragons", "melbourne", 13) for i in range(1, 5)]
    rows.append(row(99, 1999, "dragons", "melbourne", 13, "Grand Final"))
    out = mark_neutral_venues(fc.annotate(matches(rows)))
    assert not bool(out.loc[0, "is_neutral_venue"])      # regular season
    assert bool(out.iloc[-1]["is_neutral_venue"])        # grand final


def test_home_grounds_are_per_season():
    """A relocation should not make the old ground neutral retroactively."""
    df = matches([row(1, 2024, "club", "x", 10), row(2, 2024, "club", "y", 10),
                  row(3, 2025, "club", "x", 20), row(4, 2025, "club", "y", 20)])
    out = mark_neutral_venues(df)
    assert not out["is_neutral_venue"].any()


def test_missing_venue_counts_as_neutral():
    df = matches([row(1, 2025, "penrith", "cronulla", None)])
    assert bool(mark_neutral_venues(df).loc[0, "is_neutral_venue"])


def test_summary_reports_per_season(fc):
    rows = [row(i, 2025, "penrith", "cronulla", 10) for i in range(1, 5)]
    rows.append(row(9, 2025, "penrith", "cronulla", 77))
    out = neutral_venue_summary(mark_neutral_venues(matches(rows)))
    assert out.loc[0, "matches"] == 5
    assert out.loc[0, "neutral"] == 1
    assert out.loc[0, "neutral_pct"] == 20.0


def test_summary_requires_the_flag():
    with pytest.raises(ValueError):
        neutral_venue_summary(matches([row(1, 2025, "a", "b", 1)]))


# --- themed regular-season rounds -----------------------------------------
# The modern competition names rounds: "Round 10 - Magic Round",
# "Round 7 - ANZAC Round". These are ordinary rounds, not finals.


@pytest.mark.parametrize("label", [
    "Round 1",
    "Round 10 - Magic Round",
    "Round 7 - ANZAC Round",
    "Round 12 - Indigenous Round",
    "Round 25 - Telstra Together Round",
    "Round 17 - Beanie for Brain Cancer Round",     # singular, as in source
    "Round 17 - Beanies for Brain Cancer Round",    # plural, as in source
])
def test_themed_rounds_are_regular_season(fc, label):
    assert fc.is_regular_season(label)
    assert fc.stage_of(label) is None


def test_a_finals_label_starting_with_round_is_not_swallowed(fc):
    """The suffix must follow a dash, so an unknown finals format still
    fails the gate rather than passing as a regular round."""
    assert not fc.is_regular_season("Round 28 Qualifying Final")
    with pytest.raises(UnknownRoundLabel):
        fc.stage_of("Round 28 Qualifying Final")


def test_theme_is_extracted(fc):
    assert fc.theme_of("Round 10 - Magic Round") == "Magic Round"
    assert fc.theme_of("Round 7 - ANZAC Round") == "ANZAC Round"
    assert fc.theme_of("Round 1") is None
    assert fc.theme_of("Grand Final") is None


def test_annotate_adds_round_theme(fc):
    df = matches([row(1, 2025, "penrith", "cronulla", 1,
                      "Round 10 - Magic Round"),
                  row(2, 2025, "melbourne", "brisbane", 2, "Round 11")])
    out = fc.annotate(df)
    assert out.loc[0, "round_theme"] == "Magic Round"
    assert pd.isna(out.loc[1, "round_theme"])


# --- the grand final challenge --------------------------------------------


def test_grand_final_challenge_is_a_premiership_match():
    """It decided the title, so it cannot be filtered out as an exhibition.

    1951 is the clearest case: Manly won the final, South Sydney were minor
    premiers, and Souths won the challenge 42-14 and the premiership."""
    from nrl.parse.matches import classify_match_type
    assert classify_match_type("Grand Final Chall.") == "premiership"
    assert classify_match_type("Grand Final") == "premiership"
    assert classify_match_type("Grand Final Rep.") == "premiership"


def test_challenge_match_is_a_decider_stage(fc):
    df = matches([row(1, 1951, "souths", "manly-warringah", 5,
                      "Grand Final Chall.")])
    out = fc.annotate(df)
    assert out.loc[0, "finals_stage"] == "challenge_final"
    assert bool(out.loc[0, "is_decider"])


def test_challenge_outranks_the_final(fc):
    """stage_order has to put the challenge above the final and the grand
    final, because it was played after them."""
    assert (fc.stage_of("Grand Final Chall.").stage_order
            > fc.stage_of("Final").stage_order)
    assert (fc.stage_of("Grand Final Chall.").stage_order
            > fc.stage_of("Grand Final").stage_order)


def test_challenge_match_is_not_treated_as_a_home_match(fc):
    """A decider at a designated ground, like a grand final."""
    from nrl.transform import mark_neutral_venues
    df = matches([row(1, 1951, "souths", "manly-warringah", 5,
                      "Grand Final Chall.")])
    out = mark_neutral_venues(fc.annotate(df))
    assert bool(out.loc[0, "is_neutral_venue"])
