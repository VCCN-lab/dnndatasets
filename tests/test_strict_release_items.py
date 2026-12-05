"""Tests for incomplete sets, FSD50K category counts and DigiFace seeds.

A directory holding part of a set is reported as incomplete, by the
download command and by the check a download runs before writing. An
FSD50K category holding fewer clips than ``files_per_category`` is
refused. A DigiFace-1M72 request drawing an archive at random draws
the same one every time it is made.
"""

import csv

import numpy as np
import pytest
import soundfile as sf

from dnndatasets.audition import fsd50k
from dnndatasets.audition.esc50 import Esc50Downloader
from dnndatasets.audition.fsd50k import Fsd50kDownloader, Fsd50kSubsetConfig
from dnndatasets.base import DownloadConfig
from dnndatasets.vision.digiface1m72 import DigiFace1M72Downloader


@pytest.fixture
def esc50(tmp_path):
    """An ESC-50 downloader writing under ``tmp_path``."""
    return Esc50Downloader(
        config=DownloadConfig(data_dir=str(tmp_path), verbose=False)
    )


def _partial(downloader):
    """Leave the start of a download in the dataset directory."""
    root = downloader.get_dataset_dir()
    (root / "stimuli").mkdir(parents=True)
    (root / "stimuli" / "1-100038-A-14.wav").write_bytes(b"clip")
    return root


def _complete_record(root):
    """Add the description and events file to a partial set."""
    (root / "dataset_description.json").write_text('{"Name": "esc50"}')
    (root / "events_fold-1.tsv").write_text("stim_file\n")


def _complete(downloader):
    """Write a set's stimuli, description and events file."""
    root = _partial(downloader)
    _complete_record(root)
    return root


# Incomplete sets.


def test_a_set_without_its_record_is_incomplete(esc50):
    """A directory holding stimuli but no description or events file
    is not a complete set; one holding both is."""
    _partial(esc50)
    assert esc50.is_downloaded()
    assert not esc50.is_complete()

    _complete_record(esc50.get_dataset_dir())
    assert esc50.is_complete()


def test_an_absent_set_is_not_complete(esc50):
    """A dataset directory that does not exist is not complete."""
    assert not esc50.is_complete()


def test_an_incomplete_set_is_named_when_overwriting_is_refused(esc50):
    """With overwriting refused, an incomplete set raises and says it
    is incomplete."""
    _partial(esc50)

    with pytest.raises(FileExistsError, match="holds an incomplete set"):
        esc50.check_existing_dataset(force_download=False)


def test_a_complete_set_is_reported_as_existing(esc50):
    """With overwriting refused, a complete set raises without calling
    itself incomplete."""
    _complete(esc50)

    with pytest.raises(FileExistsError) as raised:
        esc50.check_existing_dataset(force_download=False)
    assert "holds an incomplete set" not in str(raised.value)


def _cli_downloader(monkeypatch, tmp_path, complete):
    """Have the CLI build a stand-in reporting a set on disk.

    The CLI's downloader lookup is replaced, so no dataset's own
    builder can start a download.
    """
    import dnndatasets.cli.main as main

    calls = []

    class _OnDisk:
        """A downloader finding a set, complete or not, on disk."""

        def __init__(self, config=None):
            """Keep nothing; the stand-in needs no configuration."""

        def get_dataset_dir(self):
            """Return a directory under the test's temporary path."""
            return tmp_path / "ds-esc50"

        def is_downloaded(self):
            """Report the directory as present."""
            return True

        def is_complete(self):
            """Report whether the set on disk is complete."""
            return complete

        def download(self):
            """Record a download the command should not start."""
            calls.append("download")
            return {"dataset_dir": tmp_path / "ds-esc50"}

    monkeypatch.setattr(
        main,
        "_downloader_for",
        lambda args, config, split_list: _OnDisk(config=config),
    )
    return calls


def test_the_cli_refuses_an_incomplete_set_without_force(
    monkeypatch, tmp_path
):
    """The download command raises on an incomplete set, naming it as
    incomplete and pointing at --force, and starts no download."""
    from dnndatasets.cli.main import cmd_download, create_parser

    calls = _cli_downloader(monkeypatch, tmp_path, complete=False)
    args = create_parser().parse_args(["download", "esc50"])

    with pytest.raises(ValueError, match="holds an incomplete set.*--force"):
        cmd_download(args)
    assert calls == []


def test_the_cli_keeps_a_complete_set(monkeypatch, tmp_path, capsys):
    """A complete set is reported as existing and kept."""
    from dnndatasets.cli.main import cmd_download, create_parser

    calls = _cli_downloader(monkeypatch, tmp_path, complete=True)
    args = create_parser().parse_args(["download", "esc50"])

    assert cmd_download(args) == 0
    assert calls == []
    assert "already exists" in capsys.readouterr().out


# FSD50K category counts.


def _fsd50k_sources(tmp_path, clips):
    """Write an eval ground truth and its clips.

    ``clips`` maps each clip name to its labels.
    """
    truth_dir = tmp_path / "ground_truth"
    truth_dir.mkdir()
    with open(truth_dir / "eval.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fname", "labels", "mids"])
        for name, labels in clips.items():
            writer.writerow([name, ",".join(labels), ""])
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    for name in clips:
        sf.write(
            audio_dir / f"{name}.wav",
            np.zeros(800, dtype=np.float32),
            8000,
            subtype="PCM_16",
        )
    return truth_dir, audio_dir


def _fsd50k_write(tmp_path, monkeypatch, clips, **fields):
    """Write the eval split of ``clips`` under a configuration."""
    truth_dir, audio_dir = _fsd50k_sources(tmp_path, clips)
    monkeypatch.setattr(
        fsd50k, "_ensure_audio", lambda *args, **kwargs: audio_dir
    )
    subset_config = Fsd50kSubsetConfig(splits=["eval"], **fields)
    config = DownloadConfig(
        data_dir=str(tmp_path),
        subset_config=subset_config,
        verbose=False,
    )
    dataset_dir = tmp_path / "ds-fsd50k"
    (dataset_dir / "stimuli").mkdir(parents=True)
    written = {}
    Fsd50kDownloader(config=config)._write_split_events(
        None,
        tmp_path / "cache",
        config,
        {},
        dataset_dir,
        {"Bark", "Meow"},
        dataset_dir / "stimuli",
        subset_config,
        truth_dir,
        written,
    )
    return written


def test_an_fsd50k_category_holding_fewer_clips_is_refused(
    tmp_path, monkeypatch
):
    """A kept category labelling fewer clips than
    ``files_per_category`` raises, naming the category."""
    clips = {"1": ["Bark"], "2": ["Bark"], "3": ["Meow"]}

    with pytest.raises(ValueError, match="Meow"):
        _fsd50k_write(tmp_path, monkeypatch, clips, files_per_category=2)


def test_a_clip_counts_for_each_of_its_labels(tmp_path, monkeypatch):
    """A clip labelled with two kept categories counts for both, so
    two clips labelled with both fill a count of two for each."""
    clips = {"1": ["Bark", "Meow"], "2": ["Bark", "Meow"]}

    written = _fsd50k_write(tmp_path, monkeypatch, clips, files_per_category=2)

    assert written == {"eval": 2}


# DigiFace-1M72 seeds.


def test_a_random_digiface72_archive_is_the_same_on_every_request():
    """Without a seed given, a request small enough for one archive
    draws the same archive every time."""
    chosen = {
        tuple(DigiFace1M72Downloader(subset_spec=500).get_download_urls())
        for _ in range(8)
    }

    assert len(chosen) == 1


def test_a_given_seed_still_decides_the_digiface72_archive():
    """A seed given in the configuration is the one the draw uses."""
    from dnndatasets.vision.digiface1m72 import DigiFace1M72SubsetConfig

    urls = {
        seed: tuple(
            DigiFace1M72Downloader(
                config=DownloadConfig(
                    subset_config=DigiFace1M72SubsetConfig(
                        num_identities=500,
                        random_seed=seed,
                    )
                )
            ).get_download_urls()
        )
        for seed in range(12)
    }

    assert len(set(urls.values())) > 1
