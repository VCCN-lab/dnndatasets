"""Tests for selecting ImageNet-1K categories through WordNet.

The hierarchy is derived from the WordNet hypernym paths of the 1000
synsets in ``imagenet1k_classes``, and loads without being given a
path. Each class is recorded under one canonical path, the longest, so
a class reachable only through a secondary path does not count towards
its ancestors there.
"""

import pytest

from dnndatasets.base import DownloadConfig
from dnndatasets.vision.imagenet1k import (
    ImageNet1KDownloader,
    get_imagenet1k_wordnet_config,
)


@pytest.fixture
def downloader(tmp_path):
    """An ImageNet-1K downloader writing into a temporary directory."""
    return ImageNet1KDownloader(config=DownloadConfig(data_dir=tmp_path))


@pytest.fixture
def hierarchy(downloader):
    """The WordNet hierarchy the downloader loads."""
    return downloader.load_wordnet_hierarchy()


def test_selecting_under_a_parent_returns_only_its_descendants(
    downloader, hierarchy
):
    """Every one of the 1000 classes has a path in the hierarchy, and
    selecting under a parent returns only that node's descendants."""
    selected = downloader.select_wordnet_categories(
        "vehicle", num_classes=10, random_seed=42
    )

    assert len(hierarchy["class_paths"]) == 1000
    assert len(selected) == 10
    for category_id in selected:
        path = hierarchy["class_paths"][category_id][0]
        assert "vehicle" in path


def test_an_unknown_parent_category_is_reported(downloader):
    """An unknown parent category raises an error naming it."""
    with pytest.raises(ValueError, match="flying_carpet"):
        downloader.select_wordnet_categories("flying_carpet", num_classes=5)


def test_the_wordnet_config_retains_the_query(tmp_path):
    """The WordNet configuration helper builds a configuration that
    keeps the query, not only the classes it resolved to, and names
    the parent category in its directory name and its record.

    A record that lists 37 identifiers without saying they came from
    vehicle at depth 4 under seed 42 cannot be re-executed. The
    resolved list implies the count, and the record also says how many
    classes were asked for.
    """
    from dnndatasets.provenance import subset_info

    config = get_imagenet1k_wordnet_config(
        parent_category="vehicle",
        max_depth=4,
        num_classes=5,
        files_per_category=3,
        selection_mode="random",
        random_seed=42,
        exclude_categories=["craft"],
        split_ratios={"train": 0.75, "validation": 0.25},
    )
    subset = config.subset_config
    record = subset_info(subset)

    assert isinstance(config, DownloadConfig)
    assert subset.category_ids
    assert subset.split_ratios == {"train": 0.75, "validation": 0.25}
    assert subset.parent_category == "vehicle"
    assert subset.max_depth == 4
    assert subset.exclude_categories == ["craft"]
    assert subset.minimize_overlap is True
    assert "node-vehicle" in subset.to_suffix()
    assert record["NumCategories"] == 5
    assert record["ParentCategory"] == "vehicle"
    assert record["MaxDepth"] == 4


def test_a_node_given_on_the_config_selects_under_that_node(downloader):
    """``parent_category`` is a field, not only a helper argument.

    A configuration built directly with ``parent_category`` selects
    under that node, as ``get_imagenet1k_wordnet_config`` does, so the
    ``ParentCategory`` that ``SubsetInfo`` records is the one the
    selection used.
    """
    from dnndatasets.vision.imagenet1k import ImageNet1KSubsetConfig

    config = ImageNet1KSubsetConfig(
        parent_category="animal",
        num_categories=20,
        category_selection_mode="random",
        random_seed=42,
    )

    selected = downloader._resolve_category_selection(config)
    under_animal = set(
        downloader.select_wordnet_categories(
            parent_category="animal", num_classes=398
        )
    )

    assert len(selected) == 20
    assert set(selected) <= under_animal


def test_a_node_and_a_depth_bound_are_both_honoured(downloader):
    """A selection under a node respects the depth bound."""
    from dnndatasets.vision.imagenet1k import ImageNet1KSubsetConfig

    config = ImageNet1KSubsetConfig(
        parent_category="vehicle", max_depth=2, num_categories=5
    )

    selected = downloader._resolve_category_selection(config)
    within_depth = set(
        downloader.select_wordnet_categories(
            parent_category="vehicle", num_classes=5, max_depth=2
        )
    )

    assert set(selected) == within_depth


def test_a_node_that_cannot_fill_the_request_is_reported(downloader):
    """A node that cannot fill the request raises, naming how many
    classes it holds."""
    from dnndatasets.vision.imagenet1k import ImageNet1KSubsetConfig

    config = ImageNet1KSubsetConfig(
        parent_category="vehicle", num_categories=400
    )

    with pytest.raises(ValueError, match="66"):
        downloader._resolve_category_selection(config)


def test_sequential_selection_under_a_node_is_supported(downloader):
    """``sequential`` is the subset configuration's default mode.

    A configuration naming a node and leaving the mode alone is
    accepted by the node selector.
    """
    selected = downloader.select_wordnet_categories(
        parent_category="vehicle",
        num_classes=4,
        selection_mode="sequential",
    )
    again = downloader.select_wordnet_categories(
        parent_category="vehicle",
        num_classes=4,
        selection_mode="sequential",
    )

    assert selected == sorted(selected)
    assert selected == again
    assert len(selected) == 4


def _write_existing_set(root, split, class_ids):
    """Write the directories a constructed ImageNet set leaves behind."""
    for class_id in class_ids:
        (root / "stimuli" / split / f"class_{class_id:04d}").mkdir(
            parents=True, exist_ok=True
        )
    return root


def test_an_existing_set_is_read_whichever_split_it_holds(
    downloader, tmp_path
):
    """The categories of an existing set are read from any split.

    A set built from the test split, or from one under any other name,
    has its categories read, so ``exclude_existing_dataset`` excludes
    them and the held-out set does not overlap it.
    """
    for split in ("train", "validation", "test", "heldout"):
        existing = _write_existing_set(tmp_path / split, split, [5, 11, 23])

        found = downloader._get_existing_categories(existing)

        assert found == {5, 11, 23}, split


def test_a_directory_that_is_not_a_class_is_refused(downloader, tmp_path):
    """A class directory without a numeric identifier raises."""
    root = tmp_path / "odd"
    (root / "stimuli" / "train" / "class_notanumber").mkdir(parents=True)

    with pytest.raises(ValueError):
        downloader._get_existing_categories(root)


def test_excluding_an_existing_set_removes_its_classes(downloader, tmp_path):
    """Excluding an existing set leaves out the classes it holds."""
    from dnndatasets.vision.imagenet1k import ImageNet1KSubsetConfig

    first = downloader.select_wordnet_categories(
        parent_category="vehicle", num_classes=10, selection_mode="sequential"
    )
    _write_existing_set(tmp_path / "first", "validation", first)

    second = downloader._resolve_category_selection(
        ImageNet1KSubsetConfig(
            parent_category="vehicle",
            num_categories=10,
            exclude_existing_dataset=str(tmp_path / "first"),
        )
    )

    assert set(first) & set(second) == set()
