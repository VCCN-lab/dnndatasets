"""Tests that every downloader can tell a complete set from a partial one.

``verify`` is what a caller asks before trusting a directory it did not
just write. The contract is the same for every dataset: a set is
complete when it carries its description and at least one events file,
and a directory without its description does not verify. Each dataset
with its own ``verify`` is checked, and one dataset stands for those
using the shared method.

The shared method also reads the combined ``events.tsv``, which
DigiFace1M72, DigiFace1M5 and THINGS write where no split is cut: a set
holding its description and that file is complete, and a set holding
its description and no events file at all is not.
"""

import pytest

from dnndatasets.base import BaseDatasetDownloader, DownloadConfig
from dnndatasets.builtin import register_builtin_datasets
from dnndatasets.registry import (
    create_dataset_downloader,
    get_dataset_downloader,
    list_available_datasets,
)


def _uses_shared_verify(name):
    """Return whether ``name`` answers ``verify`` with the shared method."""
    return get_dataset_downloader(name).verify is BaseDatasetDownloader.verify


def _names():
    """Return each dataset answering ``verify`` with its own method,
    followed by one dataset answering it with the shared method."""
    register_builtin_datasets()
    names = sorted(list_available_datasets())
    own = [name for name in names if not _uses_shared_verify(name)]
    shared = [name for name in names if _uses_shared_verify(name)]
    return own + shared[:1]


def _shared_downloader(tmp_path):
    """Return the downloader of a dataset that writes ``events.tsv`` and
    answers ``verify`` with the shared method."""
    register_builtin_datasets()
    assert _uses_shared_verify("digiface1m72")
    return create_dataset_downloader(
        "digiface1m72", config=DownloadConfig(data_dir=tmp_path)
    )


def _described_set(root):
    """Write a set's description and stimulus directory under ``root``."""
    root.mkdir(parents=True)
    (root / "dataset_description.json").write_text('{"Name": "x"}')
    (root / "stimuli").mkdir()
    return root


def _complete_set(root, split="all"):
    """Write the minimum a complete stimulus set carries."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text('{"Name": "x"}')
    (root / f"events_{split}.tsv").write_text(
        "identity_folder\tstim_file\nclass_0000\tstimuli/all/x\n"
    )
    (root / "stimuli").mkdir(exist_ok=True)
    return root


@pytest.mark.parametrize("name", _names())
def test_a_set_without_its_description_does_not_verify(name, tmp_path):
    """A set missing its dataset description does not verify."""
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    (incomplete / "events_all.tsv").write_text("identity_folder\n")
    downloader = create_dataset_downloader(
        name, config=DownloadConfig(data_dir=tmp_path)
    )

    assert downloader.verify(incomplete) is False


@pytest.mark.parametrize("name", _names())
def test_a_complete_set_verifies(name, tmp_path):
    """A set with its description and an events file verifies."""
    complete = _complete_set(tmp_path / "complete")
    downloader = create_dataset_downloader(
        name, config=DownloadConfig(data_dir=tmp_path)
    )

    assert downloader.verify(complete) is True


def test_a_set_holding_only_events_tsv_verifies(tmp_path):
    """A set with its description and only ``events.tsv`` verifies."""
    complete = _described_set(tmp_path / "complete")
    (complete / "events.tsv").write_text(
        "identity_folder\tstim_file\nclass_0000\tstimuli/x\n"
    )

    assert _shared_downloader(tmp_path).verify(complete) is True


def test_a_set_without_any_events_file_does_not_verify(tmp_path):
    """A set with its description and no events file does not verify."""
    incomplete = _described_set(tmp_path / "incomplete")
    (incomplete / "events.json").write_text("{}")

    assert _shared_downloader(tmp_path).verify(incomplete) is False
