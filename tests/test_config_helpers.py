"""Tests that the config helpers agree about what they take and return.

Each dataset offers a ``get_<name>_config`` helper, which is the
shortest documented way to describe a subset. The contract pinned here
is the one a reader relies on: a helper answers a ``DownloadConfig``
that a downloader accepts as its ``config``, and it accepts the
selection fields its own dataset's subset configuration declares
(for Food-101: ``category_names``, ``category_ids``,
``category_selection_mode``, ``semantic_categories`` and
``split_ratios``).
"""

from dnndatasets.api import (
    DownloadConfig,
    get_digiface1m72_config,
    get_food101_config,
    get_imagenet1k_config,
)

# The five Food101SubsetConfig selection fields the documented examples
# pass to the helper.
_FOOD101_SELECTION = {
    "category_names": ["pizza", "sushi"],
    "category_ids": [0, 5],
    "category_selection_mode": "random",
    "semantic_categories": ["dessert"],
    "split_ratios": {"train": 0.8, "validation": 0.2},
}


def test_the_digiface_helper_answers_a_download_configuration():
    """What the downloaders take, and what the documented examples
    pass them."""
    assert isinstance(get_digiface1m72_config(n_ids=2), DownloadConfig)


def test_the_imagenet_helper_carries_the_selection_it_was_given():
    """The ImageNet-1K helper answers a download configuration carrying
    the categories, count and splits it was given, and the data
    directory it was asked to put the set in."""
    config = get_imagenet1k_config(
        categories=["n01440764", "n01443537"],
        files_per_category=4,
        splits=["train"],
        data_dir="/tmp/example",
    )

    assert isinstance(config, DownloadConfig)
    assert config.subset_config.categories == ["n01440764", "n01443537"]
    assert config.subset_config.files_per_category == 4
    assert config.subset_config.splits == ["train"]
    assert str(config.data_dir) == "/tmp/example"


def test_the_food101_helper_forwards_the_selection_fields():
    """The Food-101 helper answers a download configuration, and each
    selection field it is given reaches the subset configuration."""
    config = get_food101_config(**_FOOD101_SELECTION)

    assert isinstance(config, DownloadConfig)
    for field, value in _FOOD101_SELECTION.items():
        assert getattr(config.subset_config, field) == value, field
