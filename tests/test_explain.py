"""Tests that tie the written explanations to the code they describe.

The failure these exist to catch is a column or a model appearing on a page
with nothing explaining it, which is easy to do and invisible until someone
reads the page and cannot tell what they are looking at.
"""

import re

import pytest

import explain
from nrl.queries import MODEL_LABELS

SCORECARD_METRICS = ("brier", "skill", "accuracy", "reliability",
                     "resolution")


def test_every_model_the_warehouse_can_load_is_explained():
    """Adding a model without explaining it should fail here, not ship."""
    assert set(explain.MODELS) == set(MODEL_LABELS)


def test_every_scorecard_column_is_explained():
    assert set(SCORECARD_METRICS) <= set(explain.METRICS)


def test_every_page_has_an_introduction():
    assert {"seasons", "scorigami", "models"} <= set(explain.PAGES)


def test_both_layers_are_always_present():
    for item in explain.ALL:
        assert item.plain.strip(), item.title
        assert item.detail.strip(), item.title


def test_an_explainer_missing_a_layer_is_refused():
    with pytest.raises(ValueError, match="both layers"):
        explain.Explainer(title="x", plain="something", detail="   ")


@pytest.mark.parametrize("item", explain.ALL, ids=lambda i: i.title)
def test_the_plain_layer_avoids_jargon(item):
    """The plain layer exists for a reader who would stop at the first
    undefined term. A word that is fine in the detail layer is a failure
    here."""
    lowered = item.plain.lower()
    found = [word for word in explain.JARGON if word in lowered]
    assert not found, f"{item.title} plain layer uses {found}"


@pytest.mark.parametrize("item", explain.ALL, ids=lambda i: i.title)
def test_the_plain_layer_stays_short(item):
    """Past a certain length it stops being the skimmable layer and the
    two-layer split has bought nothing."""
    assert len(item.plain.split()) <= 120, item.title


@pytest.mark.parametrize("item", explain.ALL, ids=lambda i: i.title)
def test_the_plain_layer_carries_no_mathematics(item):
    """Notation belongs in the detail layer. A reader who wanted it will
    open the expander."""
    assert "$$" not in item.plain, item.title
    assert not re.search(r"\\[a-zA-Z]+\{", item.plain), item.title


def test_the_detail_layer_earns_its_place():
    """If the detail says no more than the plain layer, the disclosure is
    just an extra click."""
    for item in explain.ALL:
        assert len(item.detail) > len(item.plain) * 0.6, item.title


def test_the_models_state_their_limitations():
    """A portfolio piece that lists only strengths reads as marketing."""
    for name, item in explain.MODELS.items():
        assert item.caveats, name


def test_the_scoring_section_states_its_limitations():
    assert len(explain.SCORING.caveats) >= 2


def test_maths_delimiters_are_balanced():
    """An unclosed $$ swallows the rest of the section when rendered."""
    for item in explain.ALL:
        assert item.detail.count("$$") % 2 == 0, item.title


def test_titles_are_unique_within_a_group():
    for group in (explain.MODELS, explain.METRICS, explain.PAGES):
        titles = [item.title for item in group.values()]
        assert len(titles) == len(set(titles))
