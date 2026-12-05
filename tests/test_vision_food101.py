"""Tests for Food-101 subset selection.

``Food101SubsetConfig`` declares ``categories`` and inherits ``split``
from :class:`~dnndatasets.base.SubsetConfig`. Both name what a caller
wants downloaded, and both feed the dataset directory name, so a
configuration that is not honoured produces a directory whose name
disagrees with its contents.

These exercise the resolution helpers directly; ``download()``
reaches the network.
"""

import pytest

from dnndatasets.base import DownloadConfig
from dnndatasets.vision.food101 import (
    FOOD101_SEMANTIC_CATEGORIES,
    Food101Downloader,
    Food101SubsetConfig,
)


@pytest.fixture
def downloader(tmp_path, monkeypatch):
    """A downloader whose category names resolve without the network."""
    instance = Food101Downloader(config=DownloadConfig(data_dir=tmp_path))
    monkeypatch.setattr(
        instance,
        "get_category_names",
        instance._get_fallback_category_names,
    )
    return instance


@pytest.fixture
def category_names(downloader):
    """The Food-101 category names shipped with the package."""
    return downloader._get_fallback_category_names()


def test_named_categories_are_the_ones_selected(downloader):
    """The identifiers are Food-101's own, not positions in some list.

    ``ethz/food101`` numbers ice cream 58, pizza 76 and sushi 95, and
    those numbers are what index the data being downloaded. The
    expected identifiers are written out, so a wrong shipped list cannot
    agree with itself. Integer categories are used as identifiers
    unchanged.
    """
    named = Food101SubsetConfig(categories=["pizza", "sushi", "ice_cream"])
    numbered = Food101SubsetConfig(categories=[0, 5, 10])

    assert downloader._resolve_category_selection(named) == [58, 76, 95]
    assert downloader._resolve_category_selection(numbered) == [0, 5, 10]


def test_the_number_of_categories_matches_the_directory_name(downloader):
    """``to_suffix`` and the selection must describe the same subset."""
    config = Food101SubsetConfig(categories=["pizza", "sushi", "ice_cream"])

    selected = downloader._resolve_category_selection(config)

    assert f"cat-{len(selected)}" in config.to_suffix()


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param(
            {"categories": ["pizza", "deep_fried_gravel"]}, id="categories"
        ),
        pytest.param(
            {"category_names": ["deep_fried_gravel"]}, id="category-names"
        ),
    ],
)
def test_an_unknown_category_is_reported(downloader, fields):
    """An unknown category raises ValueError naming it, in the shared
    ``categories`` field and in the Food-101 specific
    ``category_names`` field."""
    config = Food101SubsetConfig(**fields)

    with pytest.raises(ValueError, match="deep_fried_gravel"):
        downloader._resolve_category_selection(config)


def test_explicit_identifiers_win_over_names(downloader):
    """``category_ids`` takes precedence over ``categories``."""
    config = Food101SubsetConfig(category_ids=[7], categories=["pizza"])

    assert downloader._resolve_category_selection(config) == [7]


def test_the_default_selection_is_ten_categories(downloader):
    """A default configuration selects ten categories."""
    assert (
        len(downloader._resolve_category_selection(Food101SubsetConfig()))
        == 10
    )


def test_several_splits_are_honoured(downloader):
    """A list of splits is resolved as given, and a string given as
    ``splits`` resolves to a one-item list."""
    listed = Food101SubsetConfig(splits=["test"])
    named = Food101SubsetConfig(splits="test")

    assert downloader._resolve_splits(listed) == ["test"]
    assert downloader._resolve_splits(named) == ["test"]


def test_both_official_splits_are_the_default(downloader):
    """Without a split, train and test are resolved."""
    assert downloader._resolve_splits(Food101SubsetConfig()) == [
        "train",
        "test",
    ]


def test_the_shipped_names_follow_the_published_list(category_names):
    """The shipped names number 101 and carry no invented class.
    Food-101 orders its classes alphabetically, ignoring underscores;
    checking the order catches a name inserted in the wrong place,
    which shifts every identifier after it onto a different class, and
    four shipped names sit at their published identifiers."""
    assert len(category_names) == 101
    assert "cobb_salad" not in category_names
    assert "coffee" not in category_names
    assert category_names == sorted(
        category_names, key=lambda name: name.replace("_", "")
    )
    assert [
        category_names.index(name)
        for name in ("crab_cakes", "ice_cream", "pizza", "sushi")
    ] == [26, 58, 76, 95]


@pytest.fixture
def semantic_groups():
    """Food-101's semantic category groups."""
    return FOOD101_SEMANTIC_CATEGORIES


def test_every_semantic_name_is_a_published_class(
    semantic_groups, category_names
):
    """A group may only name classes Food-101 actually publishes, and
    every group names at least one.

    A name that is not a class is skipped when the group is resolved,
    so the group quietly yields fewer categories than it advertises.
    """
    named = {
        name
        for group in semantic_groups.values()
        for name in group["categories"]
    }
    empty = sorted(
        name
        for name, group in semantic_groups.items()
        if not set(group["categories"]) & set(category_names)
    )

    assert sorted(named - set(category_names)) == []
    assert empty == []


def test_a_semantic_group_resolves_to_every_class_it_names(
    downloader, semantic_groups, category_names
):
    """A semantic group resolves to the identifiers of its classes."""
    selected = downloader._resolve_semantic_categories(
        ["salads"], streaming=True
    )

    assert selected == sorted(
        category_names.index(name)
        for name in semantic_groups["salads"]["categories"]
    )


def test_an_unknown_semantic_group_is_reported(downloader):
    """An unknown semantic group raises ValueError naming it."""
    with pytest.raises(ValueError, match="pudding_adjacent"):
        downloader._resolve_semantic_categories(
            ["pudding_adjacent"], streaming=True
        )


def test_a_split_food101_does_not_publish_is_rejected(downloader):
    """Food-101 publishes train and test, and no validation split. An
    unpublished split raises ValueError naming it, whether it is listed
    beside a published one or given alone as ``split``."""
    listed = Food101SubsetConfig(splits=["train", "validation"])
    single = Food101SubsetConfig(split="validation")

    for config in (listed, single):
        with pytest.raises(ValueError, match="validation"):
            downloader._resolve_splits(config)


def test_the_catalogue_offers_only_the_names_the_resolver_accepts(
    downloader,
):
    """Every split ``available_splits`` offers is accepted.

    ``_resolve_splits`` accepts the split names the Food-101
    publication uses, and the catalogue offers the same names, not the
    mirror's ``validation``.
    """
    for split in downloader.info.available_splits:
        assert downloader._resolve_splits(
            Food101SubsetConfig(split=split)
        ) == [split]


def test_scanning_an_existing_dataset_does_not_report_it_empty(tmp_path):
    """The scan compares directory names against the category names,
    and raises when those cannot be read, so a populated directory is
    never reported as empty."""
    import pytest

    from dnndatasets.vision.food101 import Food101Downloader

    (tmp_path / "apple_pie").mkdir()
    downloader = Food101Downloader()

    def refuse():
        """Raise RuntimeError as an unreachable hub would."""
        raise RuntimeError("the hub could not be reached")

    downloader.get_category_names = refuse

    with pytest.raises(RuntimeError, match="hub"):
        downloader._get_existing_food_categories(str(tmp_path))
