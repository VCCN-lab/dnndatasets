"""Tests that Food-101 and ImageNet-1K settle a request as asked.

The Food-101 helper's defaults name what Food-101 publishes and keep
the subset configuration's seed, and an identifier Food-101 does not
publish is reported. An ImageNet-1K download without a subset
configuration downloads what the default one asks for, a stream read
within one clock tick is still downloaded, and the EXIF warning filter
lasts only as long as the download. Excluding WordNet categories by
name matches whole names, and the WordNet queries load the hierarchy
whenever none is held.

The hub is replaced by the stand-ins in ``conftest.py``: a split that
iterates over ``{"label", "image"}`` rows and names its labels, and a
Hub client reporting one commit. Nothing reaches the network.
"""

import csv
import warnings
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from dnndatasets.base import DownloadConfig
from dnndatasets.vision import imagenet1k
from dnndatasets.vision.food101 import (
    Food101Downloader,
    Food101SubsetConfig,
    get_food101_config,
)
from dnndatasets.vision.imagenet1k import (
    ImageNet1KDownloader,
    ImageNet1KSubsetConfig,
)

# The commit the stand-in Hub client reports for every repository.
_HEAD = "0123456789abcdef0123456789abcdef01234567"

# Labels 0 and 1 as Food-101 names them, then placeholders up to 100.
_FOOD_NAMES = ["apple_pie", "baby_back_ribs"] + [
    f"category_{index:03d}" for index in range(2, 101)
]

# A four-class WordNet hierarchy, root to leaf, one path per class.
_PATHS = [
    ["entity", "animal", "canine", "fox", "red_fox"],
    ["entity", "animal", "bovine", "ox"],
    ["entity", "animal", "feline", "cat", "tabby"],
    ["entity", "artifact", "vessel", "catamaran"],
]

# The class names the dataset gives the four classes, by label.
_CLASS_NAMES = [
    "red fox, Vulpes vulpes",
    "ox",
    "tabby, tabby cat",
    "catamaran",
]


def _row(label):
    """Return one hub row: a 4x4 image carrying ``label``."""
    from PIL import Image

    return {"label": label, "image": Image.new("RGB", (4, 4), (label, 0, 0))}


@pytest.fixture
def food_hub(monkeypatch, fake_split, hub_api):
    """Two images of each of two labels, standing in for every
    Food-101 split, with the Hub reporting one commit."""
    import datasets

    hub_api(_HEAD)
    rows = [_row(label) for label in range(2) for _ in range(2)]
    monkeypatch.setattr(
        datasets,
        "load_dataset",
        lambda *args, **kwargs: fake_split(
            rows, _FOOD_NAMES, not kwargs.get("streaming", False)
        ),
    )
    return rows


@pytest.fixture
def food_downloader(tmp_path, monkeypatch):
    """A Food-101 downloader whose names resolve without the network."""
    instance = Food101Downloader(config=DownloadConfig(data_dir=tmp_path))
    monkeypatch.setattr(
        instance,
        "get_category_names",
        instance._get_fallback_category_names,
    )
    return instance


def test_the_food101_helper_defaults_to_the_published_splits(
    food_hub, tmp_path
):
    """A configuration from the helper that names no splits downloads
    the two Food-101 publishes, train and test."""
    config = get_food101_config(
        data_dir=str(tmp_path),
        categories=[0, 1],
        files_per_category=1,
        verbose=False,
    )

    result = Food101Downloader(config=config).download()

    assert result["splits"] == ["train", "test"]
    written = {path.parent.parent.name for path in tmp_path.rglob("*.jpg")}
    assert written == {"train", "test"}


def test_an_unset_seed_keeps_the_configuration_default(food_downloader):
    """The helper leaves the seed to the subset configuration when it
    is given none, so a random selection drawn from the helper's
    configuration is the one the configuration's default seed draws."""
    helper = get_food101_config(
        num_categories=5, category_selection_mode="random"
    ).subset_config
    default = Food101SubsetConfig(
        num_categories=5, category_selection_mode="random"
    )

    assert helper.random_seed == default.random_seed
    assert food_downloader._resolve_category_selection(
        helper
    ) == food_downloader._resolve_category_selection(default)


def test_a_seed_given_to_the_food101_helper_is_kept():
    """A seed the caller names reaches the subset configuration."""
    config = get_food101_config(
        num_categories=5, category_selection_mode="random", random_seed=7
    )

    assert config.subset_config.random_seed == 7


@pytest.mark.parametrize(
    "ids, outside",
    [([3, 150], "150"), ([3, -1], "-1")],
)
def test_an_identifier_food101_does_not_publish_is_reported(
    food_downloader, ids, outside
):
    """Food-101 numbers its categories 0 to 100; an identifier outside
    that range raises an error naming it."""
    config = Food101SubsetConfig(category_ids=ids)

    with pytest.raises(ValueError, match=outside):
        food_downloader._resolve_category_selection(config)


@pytest.fixture
def imagenet_hub(monkeypatch, fake_split, hub_api):
    """Return a function serving ``rows`` and ``names`` as every
    ImageNet-1K split, with the Hub reporting one commit.

    ``split_class`` replaces the stand-in split class where a test
    needs one that behaves differently.
    """
    import datasets

    hub_api(_HEAD)

    def serve(rows, names, split_class=fake_split):
        """Answer every hub read with ``rows`` named by ``names``."""
        monkeypatch.setattr(
            datasets,
            "load_dataset",
            lambda *args, **kwargs: split_class(rows, names),
        )

    return serve


def _imagenet_download(data_dir, subset_config=None):
    """Run an ImageNet-1K download into ``data_dir`` and report it."""
    downloader = ImageNet1KDownloader(
        config=DownloadConfig(
            data_dir=str(data_dir),
            subset_config=subset_config,
            verbose=False,
        )
    )
    return downloader.download()


def test_a_download_without_a_subset_configuration_takes_the_default(
    imagenet_hub, tmp_path
):
    """A configuration without a subset configuration downloads the
    categories and images the default subset configuration asks for,
    into a directory named the same way."""
    imagenet_hub(
        [_row(label) for label in range(32)],
        [f"class {label}" for label in range(32)],
    )

    implicit = _imagenet_download(tmp_path / "implicit")
    explicit = _imagenet_download(
        tmp_path / "explicit", ImageNet1KSubsetConfig()
    )

    assert explicit["num_images"] > 0
    assert implicit["categories"] == explicit["categories"]
    assert implicit["num_images"] == explicit["num_images"]
    assert (
        Path(implicit["dataset_dir"]).name
        == Path(explicit["dataset_dir"]).name
    )


def test_a_stream_read_within_one_clock_tick_is_downloaded(
    imagenet_hub, tmp_path, monkeypatch
):
    """The read rate logged every hundred samples does not stop a
    download whose clock did not advance between two reports.

    The only selected image sits after the first hundred rows, so the
    rate is reported before it is reached.
    """
    imagenet_hub(
        [_row(1) for _ in range(100)] + [_row(0)], ["tench", "goldfish"]
    )
    monkeypatch.setattr(imagenet1k, "time", SimpleNamespace(time=lambda: 5.0))

    result = _imagenet_download(
        tmp_path,
        ImageNet1KSubsetConfig(
            categories=[0], files_per_category=1, streaming=True
        ),
    )

    assert result["num_images"] == 1


def _exif_warning_split(fake_split):
    """Return a split class that warns about corrupt EXIF data when
    it is read, as PIL does when it decodes such an image."""

    class _ExifSplit(fake_split):
        """A stand-in split warning about corrupt EXIF data."""

        def __iter__(self):
            """Warn about corrupt EXIF data, then iterate the rows."""
            warnings.warn(
                "Corrupt EXIF data.  Expecting to read 4 bytes but only "
                "got 0.",
                UserWarning,
            )
            return super().__iter__()

    return _ExifSplit


def _exif_filters():
    """The installed warning filters that match a corrupt-EXIF
    message."""
    return [
        entry
        for entry in warnings.filters
        if entry[1] is not None and entry[1].match("Corrupt EXIF data")
    ]


def test_the_exif_filter_lasts_as_long_as_the_download(
    imagenet_hub, fake_split, tmp_path
):
    """Corrupt-EXIF warnings raised while a download reads are not
    shown, and once the download returns no filter for them is left
    installed in the caller's process."""
    imagenet_hub(
        [_row(0), _row(1)],
        ["tench", "goldfish"],
        split_class=_exif_warning_split(fake_split),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _imagenet_download(
            tmp_path,
            ImageNet1KSubsetConfig(
                categories=[0], files_per_category=1, streaming=True
            ),
        )
        left_installed = _exif_filters()

    assert not [w for w in caught if "Corrupt EXIF" in str(w.message)]
    assert left_installed == []


def _levels(depth):
    """The hierarchy table's columns for ``depth`` levels."""
    columns = ["class_id", "synset_id", "class_name"]
    for level in range(1, depth + 1):
        columns += [
            f"category_level-{level}",
            f"description_level-{level}",
            f"num_classes_level-{level}",
        ]
    return columns


@pytest.fixture
def hierarchy_table(tmp_path):
    """The four-class hierarchy written as the downloader reads it,
    one row per class, the row index being the class's label."""
    under = Counter(name for path in _PATHS for name in set(path))
    columns = _levels(max(len(path) for path in _PATHS))
    table = tmp_path / "hierarchy.tsv"
    with table.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        for label, path in enumerate(_PATHS):
            row = [label, f"n{label:08d}", path[-1]]
            for name in path:
                row += [name, f"{name.replace('_', ' ')} (gloss)", under[name]]
            writer.writerow(row + [""] * (len(columns) - len(row)))
    return str(table)


@pytest.fixture
def wordnet_downloader(tmp_path, monkeypatch):
    """An ImageNet-1K downloader naming the four classes offline."""
    instance = ImageNet1KDownloader(config=DownloadConfig(data_dir=tmp_path))
    monkeypatch.setattr(
        instance, "get_category_names", lambda: list(_CLASS_NAMES)
    )
    return instance


@pytest.mark.parametrize(
    "excluded, expected",
    [
        (["fox"], {0}),
        (["cat"], {2}),
        (["red_fox"], {0}),
    ],
)
def test_exclusion_by_name_matches_whole_names(
    wordnet_downloader, hierarchy_table, excluded, expected
):
    """A category excludes the classes it names and the classes below
    it, and no class whose name merely contains it or is contained in
    it: "fox" leaves "ox" alone and "cat" leaves "catamaran" alone."""
    found = wordnet_downloader.get_class_ids_under_categories(
        excluded, hierarchy_table
    )

    assert set(found) == expected


def test_a_category_that_names_no_class_is_refused(
    wordnet_downloader, hierarchy_table
):
    """A category under which no class lies raises, naming it, beside
    one that names a class."""
    with pytest.raises(ValueError, match="people"):
        wordnet_downloader.get_class_ids_under_categories(
            ["fox", "people"], hierarchy_table
        )


def _explored(downloader, table):
    """The category ``explore_wordnet_category`` reports for canine."""
    return downloader.explore_wordnet_category("canine", tsv_path=table)[
        "category"
    ]


def _at_level_two(downloader, table):
    """The names ``get_wordnet_categories_at_level`` gives level 2."""
    return sorted(
        entry["name"]
        for entry in downloader.get_wordnet_categories_at_level(
            2, tsv_path=table
        )
    )


def _found(downloader, table):
    """The names ``find_wordnet_category`` finds for "fox"."""
    return sorted(
        entry["name"]
        for entry in downloader.find_wordnet_category("fox", tsv_path=table)
    )


@pytest.mark.parametrize(
    "query, expected",
    [
        (_explored, "canine"),
        (_at_level_two, ["animal", "artifact"]),
        (_found, ["fox", "red_fox"]),
    ],
)
def test_a_wordnet_query_loads_a_hierarchy_that_is_not_held(
    wordnet_downloader, hierarchy_table, query, expected
):
    """Each WordNet query loads the hierarchy when the downloader
    holds none, as the class selection does."""
    wordnet_downloader._wordnet_hierarchy = None

    assert query(wordnet_downloader, hierarchy_table) == expected
