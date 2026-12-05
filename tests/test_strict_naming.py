"""Tests that a stimulus set's directory name states what it holds.

A directory name is read back as the selection that built the set, so
it names each split in full, joins several splits with ``+`` in the
order they were requested, and counts the categories that are
selected. A configuration that leaves the count to a default is named
with that default. Counts below one and exclusions that match nothing
are refused, and a dataset description carries no author or licence
the source did not state.
"""

from typing import Any, Dict

import pytest

from dnndatasets.base import (
    BaseDatasetDownloader,
    DatasetInfo,
    DownloadConfig,
    SubsetConfig,
    per_category_quota,
)
from dnndatasets.naming import parse_dataset_name
from dnndatasets.vision.food101 import (
    Food101Downloader,
    Food101SubsetConfig,
    get_food101_config,
)
from dnndatasets.vision.imagenet1k import (
    ImageNet1KDownloader,
    ImageNet1KSubsetConfig,
    get_imagenet1k_config,
)
from dnndatasets.vision.imagenet1k_classes import (
    IMAGENET1K_SEMANTIC_CATEGORIES,
)

_DOWNLOADERS = {
    "imagenet1k": (ImageNet1KDownloader, ImageNet1KSubsetConfig),
    "food101": (Food101Downloader, Food101SubsetConfig),
}


def _config(tmp_path, subset_config=None, verbose=True):
    """A download configuration rooted in the test's directory."""
    return DownloadConfig(
        data_dir=str(tmp_path / "data"),
        cache_dir=str(tmp_path / "cache"),
        subset_config=subset_config,
        verbose=verbose,
    )


def _directory_name(name, fields, tmp_path):
    """The directory name ``name``'s downloader gives ``fields``."""
    downloader_class, config_class = _DOWNLOADERS[name]
    downloader = downloader_class(
        config=_config(tmp_path, config_class(**fields))
    )
    return downloader.get_dataset_dir().name


def _split_part(config):
    """The ``split-`` part of a configuration's suffix."""
    return config.to_suffix().split("_")[0]


def _parts(config):
    """The underscore-separated parts of a configuration's suffix."""
    return config.to_suffix().split("_")


@pytest.fixture(scope="module")
def imagenet(tmp_path_factory):
    """An ImageNet-1K downloader whose WordNet table is cached locally."""
    root = tmp_path_factory.mktemp("imagenet")
    return ImageNet1KDownloader(config=_config(root, verbose=False))


class _UndeclaredSource(BaseDatasetDownloader):
    """A dataset whose source states no authors and no licence."""

    @property
    def info(self) -> DatasetInfo:
        """Return metadata naming no licence."""
        return DatasetInfo(
            name="stub",
            description="A set written for the test, not retrieved.",
            retrieval_modes=("bulk",),
        )

    def download(self, **kwargs: Any) -> Dict[str, Any]:
        """Retrieve nothing."""
        return {}


class _DeclaredSource(_UndeclaredSource):
    """A dataset whose source states its licence."""

    @property
    def info(self) -> DatasetInfo:
        """Return metadata naming a licence."""
        return DatasetInfo(
            name="stub",
            description="A set written for the test, not retrieved.",
            license="CC BY 4.0",
            retrieval_modes=("bulk",),
        )


# Splits


@pytest.mark.parametrize(
    "fields, expected",
    [
        pytest.param(
            {"splits": "validation"}, "split-validation", id="string"
        ),
        pytest.param(
            {"splits": ["validation", "train"]},
            "split-validation+train",
            id="request-order",
        ),
        pytest.param(
            {"split_ratios": {"train": 0.75, "validation": 0.25}},
            "split-train+validation",
            id="ratios",
        ),
    ],
)
def test_imagenet_names_each_split_in_full(fields, expected):
    """An ImageNet-1K name spells each split out and joins several
    with ``+`` in the order they were requested."""
    assert _split_part(ImageNet1KSubsetConfig(**fields)) == expected


@pytest.mark.parametrize(
    "fields, expected",
    [
        pytest.param({"splits": "test"}, "split-test", id="string"),
        pytest.param(
            {"splits": ["test", "train"]},
            "split-test+train",
            id="request-order",
        ),
    ],
)
def test_food101_names_each_split_in_full(fields, expected):
    """A Food-101 name spells each split out and joins several with
    ``+`` in the order they were requested."""
    assert _split_part(Food101SubsetConfig(**fields)) == expected


@pytest.mark.parametrize(
    "fields, expected",
    [
        pytest.param(
            {"splits": ["train", "test"]}, "split-train+test", id="list"
        ),
    ],
)
def test_the_generic_configuration_names_every_split(fields, expected):
    """The generic subset configuration names every split it holds."""
    assert _split_part(SubsetConfig(**fields)) == expected


@pytest.mark.parametrize(
    "name, splits",
    [
        pytest.param("imagenet1k", ["validation", "train"], id="imagenet1k"),
        pytest.param("food101", ["test"], id="food101-one"),
    ],
)
def test_a_written_name_reads_back_as_its_splits(name, splits, tmp_path):
    """Parsing the name a downloader writes gives back the splits it
    was asked for, in the order they were asked for."""
    fields = {"splits": splits, "num_categories": 5}

    parsed = parse_dataset_name(_directory_name(name, fields, tmp_path))

    assert parsed["dataset"] == name
    assert parsed["splits"] == splits


# Category counts


@pytest.mark.parametrize(
    "selection, count",
    [
        pytest.param(
            {"category_names": ["tench", "goldfish"]},
            2,
            id="category-names",
        ),
    ],
)
def test_explicit_imagenet_categories_carry_no_count_default(selection, count):
    """``get_imagenet1k_config`` given the categories sets neither
    ``num_categories`` nor ``files_per_category``, and its name counts
    the categories given and carries no file limit."""
    subset = get_imagenet1k_config(**selection).subset_config
    parts = _parts(subset)

    assert subset.num_categories is None
    assert subset.files_per_category is None
    assert f"cat-{count}" in parts
    assert not any(part.startswith("fpc-") for part in parts)


def test_a_file_limit_given_with_categories_is_named():
    """A file limit given beside explicit categories is named."""
    subset = get_imagenet1k_config(
        category_ids=[0, 1], files_per_category=10
    ).subset_config

    assert "cat-2" in _parts(subset)
    assert "fpc-10" in _parts(subset)


def test_a_counted_imagenet_configuration_keeps_its_defaults():
    """``get_imagenet1k_config`` without categories selects 30 of them
    with 72 files each, and its name says so."""
    subset = get_imagenet1k_config().subset_config

    assert subset.num_categories == 30
    assert subset.files_per_category == 72
    assert "cat-30" in _parts(subset)
    assert "fpc-72" in _parts(subset)


@pytest.mark.parametrize(
    "name, field, values",
    [
        pytest.param(
            "imagenet1k", "category_ids", [1, 2], id="category-ids-imagenet1k"
        ),
        pytest.param(
            "food101",
            "category_names",
            ["a", "b"],
            id="category-names-food101",
        ),
    ],
)
def test_a_count_disagreeing_with_the_categories_is_refused(
    name, field, values
):
    """``num_categories`` given beside a list of a different length
    raises a ``ValueError`` naming ``num_categories``."""
    _, config_class = _DOWNLOADERS[name]

    with pytest.raises(ValueError, match="num_categories"):
        config_class(num_categories=30, **{field: values})


def test_a_count_agreeing_with_the_categories_is_named_once():
    """``num_categories`` equal to the length of the list names that
    count, as a WordNet selection records it."""
    config = ImageNet1KSubsetConfig(category_ids=[1, 2], num_categories=2)

    assert "cat-2" in _parts(config)


@pytest.mark.parametrize("name", ["food101"])
def test_named_categories_are_counted_in_the_name(name):
    """Categories given by name are counted in the name."""
    _, config_class = _DOWNLOADERS[name]

    config = config_class(category_names=["first", "second"])

    assert "cat-2" in _parts(config)


@pytest.mark.parametrize(
    "config_class, table, groups",
    [
        pytest.param(
            ImageNet1KSubsetConfig,
            IMAGENET1K_SEMANTIC_CATEGORIES,
            ["birds", "fish"],
            id="imagenet1k",
        ),
    ],
)
def test_semantic_groups_are_counted_in_the_name(config_class, table, groups):
    """Categories chosen through semantic groups are counted in the
    name, each category once however many groups hold it."""
    expected = len(
        set().union(*(table[group]["categories"] for group in groups))
    )

    config = config_class(semantic_categories=groups)

    assert f"cat-{expected}" in _parts(config)


# Default selections


@pytest.mark.parametrize(
    "config, expected",
    [
        pytest.param(
            ImageNet1KSubsetConfig(parent_category="vehicle"),
            "split-train_node-vehicle_cat-30",
            id="imagenet1k-node",
        ),
        pytest.param(
            get_food101_config().subset_config,
            "split-train+test_cat-10",
            id="food101-helper",
        ),
    ],
)
def test_a_configuration_without_a_count_names_the_default(config, expected):
    """A configuration that leaves the category count and the splits
    unset is named with the count and the splits its download takes."""
    assert config.to_suffix() == expected


# Counts below one and exclusions matching nothing


def test_a_configured_exclusion_matching_nothing_is_refused(imagenet):
    """A configuration excluding a category that names no node raises
    a ``ValueError`` naming it when its classes are resolved."""
    with pytest.raises(ValueError, match="flora"):
        imagenet._resolve_category_selection(
            ImageNet1KSubsetConfig(
                parent_category="vehicle",
                num_categories=5,
                exclude_categories=["flora"],
            )
        )


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"num_categories": 0}, id="num-categories"),
        pytest.param({"files_per_category": 0}, id="files-per-category"),
    ],
)
def test_the_imagenet_helper_refuses_a_count_of_zero(fields):
    """``get_imagenet1k_config`` given a count of zero raises a
    ``ValueError`` naming the field."""
    (field,) = fields

    with pytest.raises(ValueError, match=field):
        get_imagenet1k_config(**fields)


@pytest.mark.parametrize("count", [0])
def test_a_quota_below_one_is_refused(count):
    """``per_category_quota`` given a file count below one raises a
    ``ValueError`` naming ``files_per_category``."""
    with pytest.raises(ValueError, match="files_per_category"):
        per_category_quota(10, count, None)


# Dataset description


@pytest.mark.parametrize("field", ["Authors", "License"])
def test_an_unstated_author_or_licence_is_left_out(field, tmp_path):
    """A description of a source stating no authors and no licence
    carries neither field."""
    description = _UndeclaredSource(
        _config(tmp_path)
    ).create_dataset_description()

    assert field not in description


def test_stated_authors_and_licence_are_written(tmp_path):
    """Authors passed to the description and a licence the source
    states are written as given."""
    description = _DeclaredSource(
        _config(tmp_path)
    ).create_dataset_description(authors=["Doe, J."])

    assert description["Authors"] == ["Doe, J."]
    assert description["License"] == "CC BY 4.0"


# Existing sets


def _existing(tmp_path, verbose):
    """A downloader whose dataset directory already holds a file."""
    downloader = _UndeclaredSource(_config(tmp_path, verbose=verbose))
    dataset_dir = downloader.get_dataset_dir()
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "dataset_description.json").write_text("{}")
    return downloader


def test_a_forced_download_over_a_set_is_quiet_when_not_verbose(
    tmp_path, capsys
):
    """Forcing a download over an existing set prints nothing when
    the configuration is not verbose."""
    downloader = _existing(tmp_path, verbose=False)

    assert downloader.check_existing_dataset(force_download=True) is True
    assert capsys.readouterr().out == ""


def test_a_forced_download_over_a_set_is_logged_when_verbose(tmp_path, capsys):
    """Forcing a download over an existing set names the set's
    directory when the configuration is verbose."""
    downloader = _existing(tmp_path, verbose=True)

    downloader.check_existing_dataset(force_download=True)

    assert str(downloader.get_dataset_dir()) in capsys.readouterr().out
