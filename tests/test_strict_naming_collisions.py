"""Tests for directory names telling apart sets that select differently.

A DigiFace set names the splits it is cut into and its per-identity
image count, and an ImageNet-1K or Food-101 set names the semantic
groups it was drawn from, so two sets differing only there are
written to different directories.
"""

import pytest

from dnndatasets.vision.digiface1m5 import DigiFace1M5SubsetConfig
from dnndatasets.vision.digiface1m72 import DigiFace1M72SubsetConfig
from dnndatasets.vision.food101 import Food101SubsetConfig
from dnndatasets.vision.imagenet1k import ImageNet1KSubsetConfig

#: Each release with the fields that cut a set into splits, and the
#: per-identity image count where the release reads one.
DIGIFACE_CONFIGS = [
    pytest.param(
        DigiFace1M72SubsetConfig,
        {"split_ratios": {"train": 0.5, "test": 0.5}},
        20,
        id="1m72",
    ),
    pytest.param(DigiFace1M5SubsetConfig, {}, None, id="1m5"),
]


@pytest.mark.parametrize("config_class, ratios, images", DIGIFACE_CONFIGS)
def test_a_digiface_set_names_its_splits_and_image_count(
    config_class, ratios, images
):
    """Splits are named in full and in the order requested, and the
    per-identity image count where the release reads one."""
    config = config_class(
        num_identities=100,
        splits=["train", "test"],
        files_per_category=images,
        **ratios,
    )

    parts = config.to_suffix().split("_")

    assert "split-train+test" in parts
    assert "ids-100" in parts
    if images is not None:
        assert f"fpc-{images}" in parts


@pytest.mark.parametrize("config_class, ratios, images", DIGIFACE_CONFIGS)
def test_digiface_sets_differing_in_splits_or_count_are_apart(
    config_class, ratios, images
):
    """Sets differing only in their splits, or only in their image
    count, take different names."""
    configs = [
        config_class(num_identities=100),
        config_class(num_identities=100, splits=["train", "test"], **ratios),
    ]
    if images is not None:
        configs.append(
            config_class(num_identities=100, files_per_category=images)
        )

    names = {config.to_suffix() for config in configs}

    assert len(names) == len(configs)


@pytest.mark.parametrize(
    "config_class, first, second, expected",
    [
        pytest.param(
            ImageNet1KSubsetConfig,
            ["fish", "birds"],
            ["insects", "fish"],
            "group-birds+fish",
            id="imagenet1k",
        ),
        pytest.param(
            Food101SubsetConfig,
            ["meat"],
            ["poultry"],
            "group-meat",
            id="food101",
        ),
    ],
)
def test_semantic_groups_are_named(config_class, first, second, expected):
    """The groups a set was drawn from are named, sorted, so two
    selections of different groups take different names."""
    named = config_class(semantic_categories=first).to_suffix()
    other = config_class(semantic_categories=second).to_suffix()

    assert expected in named.split("_")
    assert named != other
