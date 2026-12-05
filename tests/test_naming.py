"""Tests that a malformed dataset name is reported, not leaked.

``parse_dataset_name`` reads a BIDS-style directory name back into the
selection it encodes. A name it cannot read raises a ``ValueError``
that says what is wrong with the name: a missing ``ds-`` prefix, or a
subset range that is not numeric.

``validate_dataset_name`` answers the same question with a return
value. One description of what malformed means serves both: the
parser raises it, the validator returns it.

A name reads back only if no value holds a separator, so
``entity_value`` keeps a value's letters and digits and drops the
rest: ``node-living_thing`` would split into ``node-living`` and a
stray ``thing``. BIDS restricts entity values to alphanumerics for the
same reason.
"""

import pytest

from dnndatasets.naming import entity_value


def test_the_parser_names_what_is_wrong_with_a_prefixless_name():
    """``foo_split-train`` has components but no ``ds-`` prefix, and the
    caller is told about their name, not about an unpacking."""
    from dnndatasets.naming import parse_dataset_name

    with pytest.raises(ValueError, match="prefix") as failure:
        parse_dataset_name("foo_split-train")

    assert "unpack" not in str(failure.value)


def test_a_subset_range_that_is_not_numeric_is_reported_alike():
    """A subset range that is not numeric raises an error naming the
    subset, and the validator returns that same reason, free of the
    parser's internal messages."""
    from dnndatasets.naming import parse_dataset_name, validate_dataset_name

    valid, reason = validate_dataset_name("ds-x_subset-atob")

    with pytest.raises(ValueError, match="subset") as failure:
        parse_dataset_name("ds-x_subset-atob")

    assert valid is False
    assert reason == str(failure.value)
    assert "invalid literal" not in reason
    assert "Failed to parse" not in reason


def test_a_name_the_parser_reads_is_valid():
    """The names this package writes stay readable."""
    from dnndatasets.naming import parse_dataset_name, validate_dataset_name

    name = "ds-imagenet1k_split-train_cat-5"

    assert validate_dataset_name(name) == (True, None)
    assert parse_dataset_name(name)["dataset"] == "imagenet1k"


def _variant_names(variants):
    """Return the sorted directory names of the variants."""
    return sorted(variant["path"].name for variant in variants)


def test_listing_variants_passes_over_a_directory_that_is_not_one(tmp_path):
    """Listing variants skips a directory whose name cannot be read."""
    from dnndatasets.naming import list_dataset_variants

    (tmp_path / "ds-imagenet1k_split-train").mkdir()
    (tmp_path / "ds-imagenet1k_subset-atob").mkdir()

    variants = list_dataset_variants(tmp_path, "imagenet1k")

    assert _variant_names(variants) == ["ds-imagenet1k_split-train"]


def test_listing_variants_leaves_out_another_dataset(tmp_path):
    """A directory matching ``*imagenet1k*`` that names another dataset,
    such as ``imagenet1k-scratch_notes`` (which parses as the dataset
    ``scratch``), is not listed as a variant of imagenet1k."""
    from dnndatasets.naming import list_dataset_variants

    (tmp_path / "ds-imagenet1k_split-train").mkdir()
    (tmp_path / "imagenet1k-scratch_notes").mkdir()

    variants = list_dataset_variants(tmp_path, "imagenet1k")

    assert _variant_names(variants) == ["ds-imagenet1k_split-train"]


@pytest.mark.parametrize(
    "value, rendered",
    [
        pytest.param(
            "living_thing trailer-truck/a.b",
            "livingthingtrailertruckab",
            id="separators",
        ),
        pytest.param("N01530575x2", "N01530575x2", id="digits-and-case"),
        pytest.param(50, "50", id="number"),
    ],
)
def test_an_entity_value_keeps_its_letters_and_digits(value, rendered):
    """A value keeps its letters and digits in their case and drops
    everything else: an underscore separates the parts of a name, a
    hyphen separates a key from its value, and spaces, slashes and
    dots go too. A number is rendered as its digits."""
    assert entity_value(value) == rendered


def test_a_value_that_is_only_separators_is_refused():
    """A value of separators alone leaves nothing, so it is refused."""
    with pytest.raises(ValueError, match="no characters"):
        entity_value("___")
