"""Selections a source cannot meet, and records naming what it lacks.

A Natural-Sounds-165 request naming an unpublished category is
refused before anything is fetched or written, and an empty category
list or a per-category count below one or above what a category
holds raises. ESC-50 refuses a per-category count below one or above
what a fold holds. DigiFace-1M5 names a size-limited subset apart from
the whole subset, and the DigiFace downloads pass the configured
retries and timeout to the shared archive fetch. The Food-101
description names the splits Food-101 publishes, and a merged
dataset's record names no invented authors.
"""

import io
import json
import zipfile

import numpy as np
import pytest
import soundfile as sf

from dnndatasets.audition.esc50 import Esc50SubsetConfig, _write_stimuli
from dnndatasets.audition.natural_sounds_165 import (
    NaturalSounds165Downloader,
    NaturalSounds165SubsetConfig,
)
from dnndatasets.base import DownloadConfig
from dnndatasets.cross_dataset import _write_merged_description
from dnndatasets.vision.digiface1m5 import (
    DigiFace1M5Downloader,
    DigiFace1M5SubsetConfig,
)
from dnndatasets.vision.food101 import Food101Downloader

#: Stimuli per category, as the published assignment names them.
NS165_ASSIGNMENT = {
    "EngSpeech": ["stim12_background_speech", "stim45_conversation"],
    "Music": ["stim28_big_band_music", "stim33_bluegrass"],
    "AniVoc": ["stim116_dog_barking", "stim138_duck_quack"],
}

#: Clips an ESC-50 fold holds of each category.
ESC50_CLIPS_PER_FOLD = 8

SAMPLE_RATE = 8000


def _wav_bytes():
    """A short silent clip, encoded as 16-bit WAV."""
    buffer = io.BytesIO()
    sf.write(
        buffer,
        np.zeros(SAMPLE_RATE // 10, dtype=np.float32),
        SAMPLE_RATE,
        format="WAV",
        subtype="PCM_16",
    )
    return buffer.getvalue()


@pytest.fixture
def ns165_sources(tmp_path):
    """A Natural-Sounds-165 archive and its category assignment.

    The archive is one flat directory of wav files, as published, and
    the assignment file maps each stimulus to its category.
    """
    root = tmp_path / "source" / "naturalsounds165"
    root.mkdir(parents=True)
    rows = []
    for category, stems in NS165_ASSIGNMENT.items():
        for stem in stems:
            (root / f"{stem}.wav").write_bytes(_wav_bytes())
            rows.append(f"{stem},{category}")
    archive = tmp_path / "ns165.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for path in root.iterdir():
            zf.write(path, f"naturalsounds165/{path.name}")
    labels = tmp_path / "category_labels.csv"
    labels.write_text("\n".join(rows) + "\n")
    return archive, labels


def _ns165_download(tmp_path, archive, labels, **fields):
    """Download Natural-Sounds-165 from local sources into ``out``."""
    downloader = NaturalSounds165Downloader(
        config=DownloadConfig(
            data_dir=str(tmp_path),
            cache_dir=str(tmp_path / "cache"),
            subset_config=NaturalSounds165SubsetConfig(**fields),
            verbose=False,
        )
    )
    return downloader.download(
        output_dir=str(tmp_path / "out"),
        archive_path=str(archive),
        category_labels_path=str(labels),
    )


def _esc50_rows(count):
    """``count`` ESC-50 rows of one category in fold 1."""
    clip = _wav_bytes()
    return [
        {
            "fold": 1,
            "category": "dog",
            "target": 0,
            "filename": f"1-{index}-A-0.wav",
            "audio": {"bytes": clip},
        }
        for index in range(count)
    ]


def _esc50_write(tmp_path, files_per_category):
    """Write fold 1 of a one-category ESC-50 source."""
    subset_config = Esc50SubsetConfig(
        folds=[1], files_per_category=files_per_category
    )
    return _write_stimuli(
        _esc50_rows(ESC50_CLIPS_PER_FOLD),
        subset_config,
        tmp_path / "stimuli",
        tmp_path,
    )


def _recording_download(calls):
    """A download helper that records its keyword arguments."""

    def download(url, path, **kwargs):
        """Record the call and write a placeholder archive."""
        calls.append(kwargs)
        path.write_bytes(b"archive")
        return True

    return download


# Natural-Sounds-165.


def test_an_unpublished_ns165_category_is_refused_before_any_work(
    tmp_path,
):
    """A category the assignment does not publish raises, naming it,
    before the archive is read and before the dataset directory is
    created."""
    missing = tmp_path / "missing"

    with pytest.raises(ValueError, match="Speech"):
        _ns165_download(
            tmp_path,
            missing / "ns165.zip",
            missing / "labels.csv",
            supercategories=["Speech"],
        )

    assert not (tmp_path / "out").exists()


def test_an_empty_ns165_category_list_is_refused(tmp_path, ns165_sources):
    """An explicit empty list of supercategories raises; it does not
    write an empty set."""
    with pytest.raises(ValueError, match="supercategories"):
        _ns165_download(tmp_path, *ns165_sources, supercategories=[])


def test_an_ns165_count_below_one_is_refused(tmp_path, ns165_sources):
    """A ``files_per_supercategory`` below one raises; it does not
    write an empty set."""
    with pytest.raises(ValueError, match="files_per_supercategory"):
        _ns165_download(tmp_path, *ns165_sources, files_per_supercategory=0)


def test_an_ns165_count_above_a_category_is_refused(tmp_path, ns165_sources):
    """A ``files_per_supercategory`` above what a selected category
    holds raises, naming the category."""
    with pytest.raises(ValueError, match="Music"):
        _ns165_download(
            tmp_path,
            *ns165_sources,
            supercategories=["Music"],
            files_per_supercategory=3,
        )


# ESC-50 and FSD50K per-category counts.


def test_a_zero_esc50_count_is_refused(tmp_path):
    """An ESC-50 ``files_per_category`` of zero raises; it does not
    write an empty fold."""
    with pytest.raises(ValueError, match="files_per_category"):
        _esc50_write(tmp_path, 0)


def test_an_esc50_count_above_a_fold_is_refused(tmp_path):
    """An ESC-50 fold holds eight clips of each category, so a
    ``files_per_category`` of nine raises, naming the count."""
    with pytest.raises(ValueError, match="files_per_category"):
        _esc50_write(tmp_path, ESC50_CLIPS_PER_FOLD + 1)


# DigiFace.


def test_a_size_limited_digiface5_subset_is_named_apart():
    """``'500_2'``, 500 identities of subset 2, and ``'2'``, all of
    subset 2, are written under different directory names."""
    limited = DigiFace1M5SubsetConfig(digiface5_subsets=["500_2"])
    whole = DigiFace1M5SubsetConfig(digiface5_subsets=["2"])

    assert limited.to_suffix() != whole.to_suffix()


def test_digiface_archives_are_fetched_with_the_configured_retries(tmp_path):
    """Each archive is fetched with the ``max_retries`` and
    ``timeout`` the download configuration names."""
    downloader = DigiFace1M5Downloader(
        config=DownloadConfig(
            data_dir=str(tmp_path),
            max_retries=7,
            timeout=11,
            verbose=False,
        )
    )
    calls = []

    downloader._fetch_archives(
        downloader.get_download_urls(), tmp_path, _recording_download(calls)
    )

    assert calls
    for kwargs in calls:
        assert kwargs.get("max_retries") == 7
        assert kwargs.get("timeout") == 11


# Descriptions.


def test_the_food101_description_names_only_published_splits(tmp_path):
    """Food-101 publishes a train and a test split, so its description
    names no validation split."""
    downloader = Food101Downloader(config=DownloadConfig(data_dir=tmp_path))

    assert "validation" not in downloader.info.description


def test_a_merged_record_names_no_authors(tmp_path):
    """The record of a merged dataset carries no Authors entry, since
    the merge has no authors to name."""
    _write_merged_description(tmp_path, "Merged", ["food101", "esc50"], 3)

    record = json.loads((tmp_path / "dataset_description.json").read_text())

    assert "Authors" not in record
