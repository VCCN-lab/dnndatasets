"""Tests for the ESC-50 dataset downloader.

A constructed set puts its items under ``stimuli/<split>/<class>/``,
for images, video and audio alike. ESC-50 names its split directory
for the fold its events file names.
"""

import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from dnndatasets.base import DownloadConfig

_ESC50_HEAD = "1111111111111111111111111111111111111111"


class _EmptySplit:
    """What the ESC-50 download reads of a Hugging Face split."""

    def cast_column(self, column, feature):
        """Return the split unchanged for any column cast."""
        return self

    def __iter__(self):
        """Iterate over no rows."""
        return iter([])


@pytest.fixture
def esc50_hub(monkeypatch, hub_api):
    """Stand in for the Hub, recording the revision each read asks for."""
    import datasets

    reads = []

    def load(*args, **kwargs):
        """Record the requested revision and return an empty split."""
        reads.append(kwargs.get("revision"))
        return _EmptySplit()

    hub_api(_ESC50_HEAD)
    monkeypatch.setattr(datasets, "load_dataset", load)
    return reads


def _esc50_description(tmp_path, revision=None):
    """Download one fold against the stand-in and read its
    description."""
    from dnndatasets.audition.esc50 import (
        Esc50Downloader,
        Esc50SubsetConfig,
    )

    result = Esc50Downloader(
        config=DownloadConfig(
            data_dir=str(tmp_path),
            subset_config=Esc50SubsetConfig(folds=[1]),
            verbose=False,
            revision=revision,
        )
    ).download()
    description = Path(result["dataset_dir"]) / "dataset_description.json"
    return json.loads(description.read_text())


def _esc50_source_version(tmp_path, revision=None):
    """Download one fold against the stand-in and read its record."""
    return _esc50_description(tmp_path, revision).get("SourceVersion")


def test_an_esc50_set_names_its_licence_by_identifier(esc50_hub, tmp_path):
    """ESC-50 is distributed under CC BY-NC-SA 4.0, and its set names
    the licence by the SPDX identifier, without a BIDSVersion."""
    description = _esc50_description(tmp_path)

    assert description["License"] == "CC-BY-NC-SA-4.0"
    assert "BIDSVersion" not in description


def test_esc50_records_the_revision_it_read(esc50_hub, tmp_path):
    """An ESC-50 set records the Hub revision it was read at."""
    recorded = _esc50_source_version(tmp_path)

    assert recorded == {
        "RepoId": "ashraq/esc50",
        "Revision": _ESC50_HEAD,
        "RepoType": "dataset",
        "Host": "https://huggingface.co",
    }
    assert esc50_hub == [_ESC50_HEAD]


def test_esc50_records_a_named_revision_unchanged(esc50_hub, tmp_path):
    """A named revision is read and recorded as given."""
    named = "0123456789abcdef0123456789abcdef01234567"

    with pytest.warns(UserWarning, match="has moved since"):
        recorded = _esc50_source_version(tmp_path, revision=named)

    assert recorded["Revision"] == named
    assert esc50_hub == [named]


def test_esc50_subset_config_rejects_invalid_fold():
    """Folds outside 1 to 5 are refused."""
    from dnndatasets.audition.esc50 import Esc50SubsetConfig

    with pytest.raises(ValueError, match="fold"):
        Esc50SubsetConfig(folds=[0])
    with pytest.raises(ValueError, match="fold"):
        Esc50SubsetConfig(folds=[6])


@pytest.mark.integration
@pytest.mark.serial
@pytest.mark.slow
def test_esc50_download_minimal_subset_writes_bids_layout(
    download_dir_with_cleanup,
):
    """A small ESC-50 download writes events, stimuli and citations."""
    from dnndatasets.audition.esc50 import (
        Esc50Downloader,
        Esc50SubsetConfig,
    )

    config = DownloadConfig(
        data_dir=str(download_dir_with_cleanup),
        subset_config=Esc50SubsetConfig(
            folds=[1],
            num_categories=2,
            files_per_category=2,
            random_seed=0,
        ),
    )
    downloader = Esc50Downloader(config=config)
    result = downloader.download()

    dataset_dir = Path(result["dataset_dir"])
    assert (dataset_dir / "dataset_description.json").is_file()

    events_tsv = dataset_dir / "events_fold-1.tsv"
    assert events_tsv.is_file()

    rows = events_tsv.read_text().strip().splitlines()
    assert len(rows) == 1 + 4  # header + 2 categories x 2 files
    header = rows[0].split("\t")
    for required in (
        "stim_id",
        "filename",
        "category",
        "target",
        "fold",
        "duration_s",
        "sample_rate",
        "channels",
    ):
        assert required in header

    assert all(row["fold"] == "1" for row in _esc50_events_rows(events_tsv))

    wavs = list((dataset_dir / "stimuli").rglob("*.wav"))
    assert len(wavs) == 4
    assert (
        dataset_dir / "sourcedata" / "citation" / "boilerplate.txt"
    ).is_file()


def _esc50_events_rows(events_tsv: Path) -> list:
    """Read an events file into one dict per row."""
    raw = events_tsv.read_text().strip().splitlines()
    header = raw[0].split("\t")
    return [dict(zip(header, row.split("\t"))) for row in raw[1:]]


@pytest.mark.integration
@pytest.mark.serial
@pytest.mark.slow
def test_esc50_download_all_folds_one_category(download_dir_with_cleanup):
    """All 5 folds, 1 category, 1 file → 5 wavs across 5 events files."""
    from dnndatasets.audition.esc50 import (
        Esc50Downloader,
        Esc50SubsetConfig,
    )

    config = DownloadConfig(
        data_dir=str(download_dir_with_cleanup),
        subset_config=Esc50SubsetConfig(
            num_categories=1,
            files_per_category=1,
            random_seed=0,
        ),
    )
    result = Esc50Downloader(config=config).download()
    dataset_dir = Path(result["dataset_dir"])

    fold_files = sorted(dataset_dir.glob("events_fold-*.tsv"))
    assert len(fold_files) == 5

    wavs = list((dataset_dir / "stimuli").rglob("*.wav"))
    assert len(wavs) == 5

    cats_seen = set()
    for fold_file in fold_files:
        rows = _esc50_events_rows(fold_file)
        assert len(rows) == 1
        cats_seen.add(rows[0]["category"])
    assert len(cats_seen) == 1  # same single category across all folds


@pytest.mark.integration
@pytest.mark.serial
@pytest.mark.slow
def test_esc50_random_seed_is_reproducible(download_dir_with_cleanup):
    """Same random_seed → identical category selection."""
    from dnndatasets.audition.esc50 import (
        Esc50Downloader,
        Esc50SubsetConfig,
    )

    def _run(target_dir):
        """Download one seeded subset and return its sorted categories."""
        config = DownloadConfig(
            data_dir=str(target_dir),
            subset_config=Esc50SubsetConfig(
                folds=[1],
                num_categories=3,
                files_per_category=1,
                random_seed=123,
            ),
        )
        result = Esc50Downloader(config=config).download()
        dataset_dir = Path(result["dataset_dir"])
        rows = _esc50_events_rows(dataset_dir / "events_fold-1.tsv")
        return sorted(r["category"] for r in rows)

    first = _run(download_dir_with_cleanup / "run1")
    second = _run(download_dir_with_cleanup / "run2")

    assert first == second
    assert len(first) == 3


@pytest.fixture
def clip():
    """One second of silence encoded as WAV bytes."""
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(16000, dtype="float32"), 16000, format="WAV")
    return buffer.getvalue()


class _Stream:
    """A stand-in for a Hugging Face dataset."""

    def __init__(self, rows):
        """Hold the rows to yield."""
        self.rows = rows

    def cast_column(self, *args, **kwargs):
        """Return the stream unchanged for any cast."""
        return self

    def select_columns(self, *args, **kwargs):
        """Return the stream unchanged for any column selection."""
        return self

    def __iter__(self):
        """Iterate over the rows."""
        return iter(self.rows)


def _stim_files(dataset_dir):
    """Every stim_file path the events files point at."""
    import csv

    paths = []
    for events in sorted(Path(dataset_dir).glob("events_*.tsv")):
        with open(events, newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                paths.append(
                    (events.stem.replace("events_", ""), row["stim_file"])
                )
    return paths


def test_esc50_puts_its_clips_under_the_fold(monkeypatch, tmp_path, clip):
    """ESC-50 writes its clips under a split directory, and its splits
    are folds, so the directory is named for the fold the events file
    names."""
    import datasets

    from dnndatasets.audition.esc50 import (
        Esc50Downloader,
        Esc50SubsetConfig,
    )

    rows = [
        {
            "filename": f"2-{index}-A-{index}.wav",
            "fold": 2,
            "category": category,
            "target": index,
            "audio": {"bytes": clip, "path": f"2-{index}-A-{index}.wav"},
        }
        for index, category in enumerate(("church_bells", "insects"))
    ]
    monkeypatch.setattr(
        datasets, "load_dataset", lambda *a, **k: _Stream(rows)
    )

    result = Esc50Downloader(
        config=DownloadConfig(
            data_dir=tmp_path,
            subset_config=Esc50SubsetConfig(folds=[2], files_per_category=1),
            show_progress=False,
        )
    ).download()

    root = Path(result["dataset_dir"])
    written = _stim_files(root)
    assert written
    for split, path in written:
        assert path.startswith(f"stimuli/{split}/"), path
    assert (root / "events_fold-2.tsv").is_file()
    assert (root / "stimuli" / "fold-2").is_dir()
