"""Tests for resolving a dataset's subset configuration.

A caller holding a dataset name and a mapping of parameters has to
reach that dataset's own configuration class: the generic
:class:`SubsetConfig` declares none of the dataset-specific fields, so
building one from an ImageNet-1K hierarchy query raises a ``TypeError``
from the dataclass that does not name what was wrong.

Resolution reads the registry, which knows which downloader each name
reaches, and checks the parameters against the configuration class
that downloader declares.
"""

import pytest

from dnndatasets.api import (
    SubsetConfig,
    build_subset_config,
    subset_config_class,
)
from dnndatasets.builtin import BUILTIN_DATASETS
from dnndatasets.vision.imagenet1k import ImageNet1KSubsetConfig


def test_a_dataset_resolves_to_its_own_configuration_class():
    """Every builtin dataset resolves to a configuration class.
    ImageNet-1K's hierarchy query is nothing but dataset-specific
    fields, so the generic class cannot carry it, and ImageNet-1K
    resolves to its own."""
    for name, _ in BUILTIN_DATASETS:
        resolved = subset_config_class(name)
        assert issubclass(resolved, SubsetConfig), name

    assert subset_config_class("imagenet1k") is ImageNet1KSubsetConfig


def test_an_unregistered_dataset_is_refused():
    """An unregistered dataset name raises an error naming the
    dataset."""
    with pytest.raises(ValueError, match="nosuchdataset"):
        subset_config_class("nosuchdataset")


def test_a_configuration_is_built_from_a_mapping():
    """A specification arrives as a mapping, from JSON or from a
    grid, and has to reach the right class with its values intact."""
    built = build_subset_config(
        "imagenet1k",
        {
            "parent_category": "artifact",
            "num_categories": 5,
            "random_seed": 17,
        },
    )

    assert isinstance(built, ImageNet1KSubsetConfig)
    assert built.parent_category == "artifact"
    assert built.num_categories == 5
    assert built.random_seed == 17


def test_a_parameter_the_dataset_does_not_declare_is_refused():
    """A parameter the dataset does not declare raises an error naming
    the dataset and the parameters it does declare, and a parameter of
    another dataset, such as DigiFace's ``identity_range``, is refused
    for ImageNet-1K too."""
    with pytest.raises(ValueError) as refused:
        build_subset_config("imagenet1k", {"parent_categorie": "artifact"})

    message = str(refused.value)
    assert "parent_categorie" in message
    assert "imagenet1k" in message
    with pytest.raises(ValueError, match="identity_range"):
        build_subset_config("imagenet1k", {"identity_range": [0, 10]})


def test_a_singular_split_is_read_as_one_split():
    """``split`` is documented on the configuration, and twelve of the
    thirteen datasets read ``splits`` alone, so a singular ``split``
    becomes a one-element ``splits``. The normalisation belongs to the
    base class, so a dataset's own configuration inherits it, and a
    ``splits`` list a caller already stated is left alone."""
    generic = SubsetConfig(split="validation")
    dataset = build_subset_config(
        "imagenet1k", {"parent_category": "artifact", "split": "validation"}
    )
    listed = SubsetConfig(splits=["train", "validation"])

    assert generic.splits == ["validation"]
    assert dataset.splits == ["validation"]
    assert listed.splits == ["train", "validation"]
