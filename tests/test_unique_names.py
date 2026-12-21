"""Tests that a set's name is unique to the request that built it.

A set's directory name keeps its readable parts (splits, categories,
counts), states ``seed-<n>`` when a seed is given, and ends with
``id-`` and eight hex digits, a digest of the whole request. Two
requests that differ in anything, including what the readable parts
leave out (which categories a long list holds, the items or sets
excluded, the seed, a pinned source revision), are written to two
directories. The same request is written to the same name in any data
directory, so a set rebuilt from its specification elsewhere carries
the name it had.
"""

import pytest

from dnndatasets.base import DownloadConfig
from dnndatasets.naming import parse_dataset_name, validate_dataset_name
from dnndatasets.registry import create_dataset_downloader, subset_config_class
from dnndatasets.vision.food101 import Food101SubsetConfig
from dnndatasets.vision.imagenet1k import ImageNet1KSubsetConfig

#: Every registered dataset.
DATASETS = [
    "audioset",
    "digiface1m5",
    "digiface1m72",
    "ecoset",
    "esc50",
    "food101",
    "fsd50k",
    "hmdb51",
    "imagenet1k",
    "natural-sounds-165",
    "things",
    "ucf101",
    "vggsound",
]

#: Eight ImageNet-1K categories.
EIGHT = [
    "n02099601",
    "n02504458",
    "n01531178",
    "n01843383",
    "n04285008",
    "n03930630",
    "n03481172",
    "n04154565",
]

#: Eight categories again, one of them another.
OTHER_EIGHT = EIGHT[:7] + ["n02123045"]


def _name(data_dir, dataset, subset_config=None, **fields):
    """The directory name a downloader gives a request."""
    downloader = create_dataset_downloader(
        dataset,
        config=DownloadConfig(
            data_dir=str(data_dir),
            subset_config=subset_config,
            verbose=False,
            **fields,
        ),
    )
    return downloader.get_dataset_dir().name


def _imagenet(**fields):
    """Eight ImageNet-1K categories, six images each, two thirds of
    them for training; ``fields`` replace any of these."""
    request = {
        "categories": EIGHT,
        "files_per_category": 6,
        "splits": ["train", "validation"],
        "split_ratios": {"train": 2 / 3, "validation": 1 / 3},
        "streaming": False,
        "random_seed": 42,
    }
    request.update(fields)
    return ImageNet1KSubsetConfig(**request)


def _imagenet_name(data_dir, **fields):
    """The name of an ImageNet-1K request built by ``_imagenet``."""
    return _name(data_dir, "imagenet1k", _imagenet(**fields))


@pytest.mark.parametrize("dataset", DATASETS)
def test_every_set_name_ends_with_a_request_id(
    dataset, tmp_path, readable_name
):
    """With or without a subset configuration, every dataset's name
    ends with ``_id-`` and eight hex digits."""
    readable_name(_name(tmp_path, dataset))
    readable_name(_name(tmp_path, dataset, subset_config_class(dataset)()))


def test_two_lists_of_eight_categories_get_two_names(tmp_path):
    """Lists of the same length that differ in one category are
    written to two directories."""
    assert _imagenet_name(tmp_path) != _imagenet_name(
        tmp_path, categories=OTHER_EIGHT
    )


def test_each_item_exclusion_gets_its_own_name(tmp_path):
    """Excluding nothing, the items of one earlier set, the items of
    two, or items named one by one gives four names."""
    first = str(tmp_path / "sets" / "ds-first")
    second = str(tmp_path / "sets" / "ds-second")
    names = {
        _imagenet_name(tmp_path),
        _imagenet_name(tmp_path, exclude_items_from=first),
        _imagenet_name(tmp_path, exclude_items_from=[first, second]),
        _imagenet_name(tmp_path, exclude_items=["train/10"]),
    }

    assert len(names) == 4


def test_a_category_exclusion_gets_its_own_name(tmp_path):
    """A set leaving out an earlier set's categories is not written
    to the name of the same request without the exclusion."""
    earlier = str(tmp_path / "sets" / "ds-earlier")

    assert _imagenet_name(tmp_path) != _imagenet_name(
        tmp_path, exclude_existing_dataset=earlier
    )


def test_two_seeds_get_two_names_each_stating_its_seed(tmp_path):
    """Requests differing only in their seed get two names, and each
    states its seed as ``seed-<n>``."""
    seeded = _imagenet_name(tmp_path, random_seed=42)
    reseeded = _imagenet_name(tmp_path, random_seed=7)

    assert seeded != reseeded
    assert "seed-42" in seeded.split("_")
    assert "seed-7" in reseeded.split("_")


def test_a_name_without_a_seed_states_none(tmp_path):
    """A request without a seed has no ``seed-`` part."""
    name = _imagenet_name(tmp_path, random_seed=None)

    assert not any(part.startswith("seed-") for part in name.split("_"))


def test_a_pinned_source_revision_gets_its_own_name(tmp_path):
    """A request pinned to a source revision is not written to the
    name of the same request reading the current revision."""
    pinned = _name(
        tmp_path,
        "imagenet1k",
        _imagenet(),
        revision="49e2ee26f3810fb5a7536bbf732a7b07389a47b5",
    )

    assert pinned != _imagenet_name(tmp_path)


def test_the_same_request_gets_the_same_name_anywhere(tmp_path):
    """The same request, excluding the same earlier set kept under a
    different directory, gets one name in two data directories."""
    here = _imagenet_name(
        tmp_path / "here",
        exclude_items_from=str(tmp_path / "here" / "ds-earlier"),
    )
    there = _imagenet_name(
        tmp_path / "there",
        exclude_items_from=str(tmp_path / "elsewhere" / "ds-earlier"),
    )

    assert here == there


def test_settings_outside_the_request_leave_the_name_alone(tmp_path):
    """A token, a cache directory and verbose output do not change
    which set is built, and do not change its name."""
    plain = _imagenet_name(tmp_path)
    configured = _name(
        tmp_path,
        "imagenet1k",
        _imagenet(),
        auth_token="hf_not_a_real_token",
        cache_dir=str(tmp_path / "cache"),
    )

    assert configured == plain
    assert "hf_not_a_real_token" not in configured


def test_split_and_splits_stating_one_split_share_a_name(tmp_path):
    """``split="train"`` and ``splits=["train"]`` request the same set
    and get the same name."""
    single = Food101SubsetConfig(split="train", num_categories=5)
    listed = Food101SubsetConfig(splits=["train"], num_categories=5)

    assert _name(tmp_path, "food101", single) == _name(
        tmp_path, "food101", listed
    )


def test_the_parser_reads_the_seed_and_the_request_id():
    """``seed-`` reads back as the seed and ``id-`` as the request id,
    and a name carrying both is valid."""
    name = "ds-imagenet1k_split-train_cat-8_fpc-6_seed-42_id-3f9a2c1e"

    parsed = parse_dataset_name(name)

    assert parsed["random_seed"] == 42
    assert parsed["request_id"] == "3f9a2c1e"
    assert validate_dataset_name(name) == (True, None)


def test_a_written_name_reads_back_its_seed(tmp_path):
    """The name a downloader writes parses to the seed it was given."""
    name = _imagenet_name(tmp_path, random_seed=17)

    assert parse_dataset_name(name)["random_seed"] == 17
