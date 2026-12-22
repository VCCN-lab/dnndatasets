"""Tests that every dataset names a stimulus's category alike.

The events column holding the category is ``category`` in every
dataset. Each downloader states what its source calls the category,
and the events sidecar records that as ``OriginalName``, so a reader
can find the category in the source's own files and documentation.
"""

import pytest

from dnndatasets.base import DownloadConfig
from dnndatasets.registry import create_dataset_downloader

#: What each source calls the category of a stimulus.
SOURCE_NAMES = {
    "audioset": "positive_labels",
    "digiface1m5": "identity",
    "digiface1m72": "identity",
    "ecoset": "category",
    "esc50": "category",
    "food101": "label",
    "fsd50k": "labels",
    "hmdb51": "action category",
    "imagenet1k": "label",
    "natural-sounds-165": "category",
    "things": "concept",
    "ucf101": "action category",
    "vggsound": "label",
}


def test_every_registered_dataset_has_a_source_name():
    """The table covers every registered dataset."""
    from dnndatasets.registry import list_available_datasets

    assert set(list_available_datasets()) == set(SOURCE_NAMES)


@pytest.mark.parametrize("name, source_name", sorted(SOURCE_NAMES.items()))
def test_each_downloader_states_its_source_name(name, source_name, tmp_path):
    """A downloader's ``category_original_name`` is its source's term."""
    downloader = create_dataset_downloader(
        name, config=DownloadConfig(data_dir=str(tmp_path), verbose=False)
    )

    assert downloader.category_original_name == source_name
