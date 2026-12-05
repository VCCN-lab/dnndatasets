"""Tests for searching categories across datasets.

A failure while listing a dataset's categories is raised, so it is
distinguishable from a dataset with no categories to list, and a
dataset that lists nothing is reported as unsearched. Any downloader
that can list its categories is searched, whatever its registry name.
"""

from typing import Any, Dict, List
from unittest.mock import patch

import pytest

from dnndatasets.cross_dataset import (
    _get_dataset_categories,
    search_categories,
)


class ListsItsCategories:
    """A downloader class that can name its categories."""

    def __init__(self, config: Any = None) -> None:
        """Keep the configuration it is given."""
        self.config = config

    def get_category_names(self) -> List[str]:
        """Return two category names."""
        return ["deep_dish_pizza", "sushi"]


class ListsNothing:
    """A downloader class with no way to name its categories."""

    def __init__(self, config: Any = None) -> None:
        """Keep the configuration it is given."""
        self.config = config


class Raises:
    """A downloader whose listing fails, as a network failure would."""

    def __init__(self, config: Any = None) -> None:
        """Keep the configuration it is given."""
        self.config = config

    def get_category_names(self) -> List[str]:
        """Raise ConnectionError as an unreachable mirror would."""
        raise ConnectionError("the mirror did not answer")


def _categories(names: List[str]) -> Dict[str, Dict[str, Any]]:
    """Return a category listing for the given names."""
    return {
        name: {"name": name.replace("_", " "), "semantic_categories": []}
        for name in names
    }


def test_a_downloader_is_searched_for_listing_not_for_its_name():
    """Any downloader that can list its categories is searched, and
    Food-101's categories carry their semantic groups."""
    listed = _get_dataset_categories(ListsItsCategories, "not-in-any-list")
    food101 = _get_dataset_categories(ListsItsCategories, "food101")

    assert sorted(listed) == ["deep_dish_pizza", "sushi"]
    assert listed["deep_dish_pizza"]["name"] == "deep dish pizza"
    assert food101["sushi"]["semantic_categories"]


def test_a_downloader_that_cannot_list_its_categories_lists_none():
    """A downloader with no category listing yields an empty map."""
    assert _get_dataset_categories(ListsNothing, "stub") == {}


def test_a_failure_to_list_categories_is_raised():
    """A listing that failed is not reported as an empty listing."""
    with pytest.raises(ConnectionError):
        _get_dataset_categories(Raises, "stub")


def test_an_unknown_match_mode_is_refused_before_anything_is_searched():
    """An unknown match mode raises even when no dataset is searched."""
    with pytest.raises(ValueError, match="match_mode"):
        search_categories("pizza", datasets=[], match_mode="telepathy")


def test_a_dataset_that_lists_nothing_is_reported_as_unsearched():
    """A dataset that lists no categories is named in a warning."""
    with patch(
        "dnndatasets.cross_dataset._get_dataset_categories",
        return_value={},
    ):
        with pytest.warns(UserWarning, match="esc50"):
            results = search_categories("pizza", datasets=["esc50"])

    assert results == {}


def test_a_match_is_scored_and_returned():
    """An exact match is returned with a score of 1.0."""
    with patch(
        "dnndatasets.cross_dataset._get_dataset_categories",
        return_value=_categories(["pizza", "sushi"]),
    ):
        results = search_categories("pizza", datasets=["food101"])

    assert [match.category_id for match in results["food101"]] == ["pizza"]
    assert results["food101"][0].match_score == 1.0


def test_an_unregistered_dataset_is_refused():
    """A name the registry does not hold raises ValueError naming it."""
    with pytest.raises(ValueError, match="no-such-dataset"):
        search_categories("pizza", datasets=["no-such-dataset"])
