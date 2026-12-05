"""Tests the category names an ImageNet-1K download reports.

``download()`` returns ``categories`` alongside the image count, which
is what a caller reads to learn what it fetched. The names are the
dataset's own, indexed by label, as in the ``class_name`` column of
every events row.
"""

import pytest

from dnndatasets.vision.imagenet1k import _category_names

# Three real ImageNet-1K labels, at the indices the dataset gives them.
_NAMES = ["tench", "goldfish", "great white shark"]


def test_the_order_of_the_selection_is_kept():
    """A selected label is reported by the dataset's name for it, in
    the order of the selection, which callers pair with their own
    request."""
    assert _category_names([2, 0, 1], _NAMES) == [
        "great white shark",
        "tench",
        "goldfish",
    ]


def test_no_names_loaded_refuses_every_label():
    """With no names loaded, every label is outside them and raises."""
    with pytest.raises(ValueError, match="7"):
        _category_names([7], [])
