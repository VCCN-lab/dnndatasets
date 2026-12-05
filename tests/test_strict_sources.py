"""Sources that are missing, damaged or too small are refused.

Each test sets up a source that cannot provide what was asked for (a
held-out set that does not exist, a failed transfer, fewer items or
categories than requested) and checks that the package raises.
"""

import pytest

from dnndatasets.base import DownloadConfig, per_category_quota
from dnndatasets import utils
from dnndatasets.vision import digiface1m72
from dnndatasets.vision.digiface1m5 import DigiFace1M5Downloader
from dnndatasets.vision.digiface1m72 import (
    DigiFace1M72Downloader,
    _get_existing_digiface_identities,
)
from dnndatasets.vision.food101 import (
    Food101Downloader,
    Food101SubsetConfig,
)
from dnndatasets.vision.imagenet1k import (
    ImageNet1KDownloader,
    ImageNet1KSubsetConfig,
)

NAMES = [f"category_{index:03d}" for index in range(1000)]


@pytest.fixture
def imagenet(tmp_path, monkeypatch):
    """An ImageNet-1K downloader whose names resolve offline."""
    instance = ImageNet1KDownloader(config=DownloadConfig(data_dir=tmp_path))
    monkeypatch.setattr(instance, "get_category_names", lambda: NAMES)
    return instance


@pytest.fixture
def food101(tmp_path, monkeypatch):
    """A Food-101 downloader whose names resolve offline."""
    instance = Food101Downloader(config=DownloadConfig(data_dir=tmp_path))
    monkeypatch.setattr(
        instance,
        "get_category_names",
        instance._get_fallback_category_names,
    )
    return instance


def test_a_missing_imagenet_set_to_exclude_is_refused(imagenet, tmp_path):
    """Excluding a set that does not exist raises."""
    with pytest.raises(FileNotFoundError, match="missing-set"):
        imagenet._get_existing_categories(tmp_path / "missing-set")


def test_a_missing_food101_set_to_exclude_is_refused(food101, tmp_path):
    """Excluding a Food-101 set that does not exist raises."""
    with pytest.raises(FileNotFoundError, match="missing-set"):
        food101._get_existing_food_categories(str(tmp_path / "missing-set"))


def test_a_missing_digiface_set_to_exclude_is_refused(tmp_path):
    """Excluding a DigiFace set that does not exist raises."""
    with pytest.raises(FileNotFoundError, match="missing-set"):
        _get_existing_digiface_identities(tmp_path / "missing-set")


def test_a_digiface_set_without_stimuli_is_refused(tmp_path):
    """Excluding a DigiFace set without a stimuli tree raises."""
    dataset = tmp_path / "ds-digiface1m72"
    dataset.mkdir()

    with pytest.raises(FileNotFoundError, match="stimuli"):
        _get_existing_digiface_identities(dataset)


def test_identities_in_every_split_are_excluded(tmp_path):
    """Identities in a ``test`` split count as held, like any other."""
    for split, identity in [("train", "id_000001"), ("test", "id_000002")]:
        (tmp_path / "ds" / "stimuli" / split / identity).mkdir(parents=True)

    assert _get_existing_digiface_identities(tmp_path / "ds") == {1, 2}


def test_a_failed_archive_download_is_refused(tmp_path, monkeypatch):
    """An archive that could not be fetched stops the download."""
    downloader = DigiFace1M5Downloader(
        config=DownloadConfig(data_dir=tmp_path)
    )
    monkeypatch.setattr(
        downloader,
        "get_download_urls",
        lambda *args, **kwargs: ["https://example.org/subset_1.zip"],
    )
    monkeypatch.setattr(
        utils, "download_file_with_progress", lambda *a, **k: False
    )

    with pytest.raises(RuntimeError, match="subset_1.zip"):
        downloader.download()


def test_a_default_digiface72_download_names_the_archive_it_failed(
    tmp_path, monkeypatch
):
    """Without a subset configuration, DigiFace-1M72 fetches subset 1,
    and a failed fetch stops the download and names that archive."""
    downloader = DigiFace1M72Downloader(
        config=DownloadConfig(data_dir=tmp_path, cache_dir=tmp_path / "cache")
    )
    monkeypatch.setattr(
        digiface1m72, "download_file_with_progress", lambda *a, **k: False
    )

    with pytest.raises(RuntimeError, match="subjects_0-1999_72_imgs.zip"):
        downloader.download()


def test_more_files_than_a_category_holds_are_refused():
    """Asking for more items than a category holds raises."""
    with pytest.raises(ValueError, match="40.*10|10.*40"):
        per_category_quota(10, 40, None)


def test_more_imagenet_categories_than_exist_are_refused(imagenet):
    """Asking for more than 1,000 ImageNet-1K categories raises."""
    with pytest.raises(ValueError, match="1001"):
        imagenet._resolve_category_selection(
            ImageNet1KSubsetConfig(num_categories=1001)
        )


def test_more_food101_categories_than_exist_are_refused(food101):
    """Asking for more than 101 Food-101 categories raises."""
    with pytest.raises(ValueError, match="102"):
        food101._resolve_category_selection(
            Food101SubsetConfig(num_categories=102)
        )
