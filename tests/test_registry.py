"""
Tests for dnndatasets.registry module.

The registry is how dnndatasets keeps track of available datasets. It
maps a dataset name ("imagenet1k") to the downloader class to use.

This file tests listing the registered datasets, reading their
information, creating their downloaders, how a failure to read the
information reaches the caller, and that registering the built-in
datasets twice lists each of them once.
"""

import pytest

from dnndatasets.api import (
    create_dataset_downloader,
    get_all_dataset_info,
    get_dataset_info,
    list_available_datasets,
)
from dnndatasets.base import BaseDatasetDownloader
from dnndatasets.builtin import register_builtin_datasets
from dnndatasets.registry import _global_registry, register_dataset

register_builtin_datasets()


def test_every_listed_dataset_has_info_and_a_downloader():
    """Every listed dataset has a lowercase name without spaces, info
    in the catalogue under that name, and a downloader reporting it."""
    datasets = list_available_datasets()
    all_info = get_all_dataset_info()

    assert len(datasets) == 13, datasets
    assert sorted(all_info) == sorted(datasets)
    for name in datasets:
        assert name == name.lower() and " " not in name, name
        assert all_info[name].name == name
        assert get_dataset_info(name).name == name
        assert create_dataset_downloader(name).info.name == name


class _BrokenDownloader(BaseDatasetDownloader):
    """A downloader whose metadata raises when read."""

    @property
    def info(self):
        """Raise as metadata naming an unknown licence would."""
        raise RuntimeError("licence_id is not in the vocabulary")

    def download(self, output_dir=None, config=None, **kwargs):
        """Raise, since this downloader retrieves nothing."""
        raise NotImplementedError

    def verify(self, dataset_path):
        """Report the dataset as not verified."""
        return False


@pytest.fixture
def broken_registration():
    """Register ``_BrokenDownloader`` and restore the registry after."""
    saved = dict(_global_registry._datasets)
    register_dataset("broken-on-purpose", _BrokenDownloader)
    yield
    _global_registry._datasets.clear()
    _global_registry._datasets.update(saved)


def test_a_downloader_whose_info_raises_is_not_reported_as_absent(
    broken_registration,
):
    """A registered downloader whose ``info`` raises propagates the
    error to the caller asking for its info."""
    with pytest.raises(RuntimeError, match="vocabulary"):
        get_dataset_info("broken-on-purpose")


_BUILTIN_NAMES = (
    "digiface1m5",
    "digiface1m72",
    "imagenet1k",
    "food101",
    "esc50",
    "natural-sounds-165",
    "audioset",
    "vggsound",
    "fsd50k",
    "ecoset",
)


@pytest.fixture
def isolated_registry():
    """Restore the global registry after each test."""
    from dnndatasets.registry import _global_registry

    saved = dict(_global_registry._datasets)
    yield
    _global_registry._datasets.clear()
    _global_registry._datasets.update(saved)


def test_register_builtin_datasets_is_idempotent(isolated_registry):
    """Registering the built-in datasets, once or twice, lists every
    one of them once."""
    from dnndatasets.builtin import register_builtin_datasets
    from dnndatasets.registry import (
        _global_registry,
        list_available_datasets,
    )

    _global_registry._datasets.clear()
    register_builtin_datasets()
    register_builtin_datasets()

    names = list_available_datasets()
    assert len(names) == len(set(names))
    for required in _BUILTIN_NAMES:
        assert required in names
