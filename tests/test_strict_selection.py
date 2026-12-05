"""Selections that cannot be filled as requested are refused.

Each test sets up a request that the data cannot satisfy in full (a
ratio for a split that is not requested, a split that receives
nothing, more identities than the named subsets hold, an exclusion
covering every archive, fewer categories than requested after
exclusion, a merge source without the split's events file) and checks
that the package raises.
"""

import pytest

from dnndatasets.base import DownloadConfig
from dnndatasets.cross_dataset import MultiDatasetDownloader
from dnndatasets.partition import partition_items
from dnndatasets.quotas import split_shares
from dnndatasets.vision.digiface1m5 import (
    DigiFace1M5Downloader,
    DigiFace1M5SubsetConfig,
)
from dnndatasets.vision.digiface1m72 import (
    DigiFace1M72Downloader,
    DigiFace1M72SubsetConfig,
)
from dnndatasets.vision.food101 import (
    Food101Downloader,
    Food101SubsetConfig,
)


def _digiface5(tmp_path, subset_config, selection_mode="sequential"):
    """A DigiFace-1M5 downloader for ``subset_config``."""
    return DigiFace1M5Downloader(
        config=DownloadConfig(data_dir=tmp_path, subset_config=subset_config),
        selection_mode=selection_mode,
    )


def _digiface72(tmp_path, selection_mode="sequential"):
    """A DigiFace-1M72 downloader with a default configuration."""
    return DigiFace1M72Downloader(
        config=DownloadConfig(data_dir=tmp_path),
        selection_mode=selection_mode,
    )


def test_a_ratio_for_an_unrequested_split_is_refused():
    """A ratio naming a split that is not downloaded raises."""
    with pytest.raises(ValueError, match="test"):
        split_shares(100, ["train"], {"train": 0.6, "test": 0.4})


def test_a_share_below_one_item_is_refused():
    """A split whose share rounds to no items raises."""
    with pytest.raises(ValueError, match="validation"):
        split_shares(
            3, ["train", "validation"], {"train": 0.9, "validation": 0.1}
        )


def test_a_stratum_too_small_for_every_split_is_refused():
    """Partitioning one item into two splits raises, naming the empty one."""
    with pytest.raises(ValueError, match="train"):
        partition_items(
            range(1),
            ["train", "validation"],
            {"train": 0.5, "validation": 0.5},
            seed=17,
        )


def test_more_identities_than_the_subsets_hold_are_refused(tmp_path):
    """Asking more identities than the named subsets hold raises,
    before the selection mode is consulted."""
    config = DigiFace1M5SubsetConfig(
        digiface5_subsets=[1], num_identities=40000
    )
    downloader = _digiface5(tmp_path, config, "random")

    with pytest.raises(ValueError, match="40000"):
        downloader._select_target_identities(config)


def test_every_archive_excluded_is_refused(tmp_path):
    """An exclusion covering every archive raises."""
    downloader = _digiface72(tmp_path)
    config = DigiFace1M72SubsetConfig(digiface72_subsets=[1])
    config.num_identities = 10

    with pytest.raises(ValueError, match="excluded"):
        downloader._select_minimal_subsets(
            config,
            downloader.get_subset_ranges(),
            downloader.get_subset_urls(),
            set(range(0, 2000)),
        )


def test_too_few_food101_categories_after_exclusion_are_refused(
    tmp_path, monkeypatch
):
    """Exclusion leaving fewer categories than requested raises."""
    downloader = Food101Downloader(config=DownloadConfig(data_dir=tmp_path))
    names = downloader._get_fallback_category_names()
    monkeypatch.setattr(downloader, "get_category_names", lambda: names)
    existing = tmp_path / "existing"
    for name in names[:100]:
        (existing / name).mkdir(parents=True)
    config = Food101SubsetConfig(
        num_categories=5, exclude_existing_dataset=str(existing)
    )

    with pytest.raises(ValueError, match="5"):
        downloader._without_existing_categories(config, [0, 1, 2, 3, 4])


def test_a_merge_source_without_the_split_is_refused(tmp_path):
    """Merging a set that lacks the split's events file raises."""
    merger = MultiDatasetDownloader.__new__(MultiDatasetDownloader)
    source = tmp_path / "source"
    source.mkdir()
    merger.download_results = {"source": {"dataset_dir": str(source)}}
    stimuli = tmp_path / "merged" / "stimuli"
    stimuli.mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="events_train.tsv"):
        merger._copy_dataset_stimuli([], ["source"], ["train"], stimuli)
