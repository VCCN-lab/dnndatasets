"""Tests for the Natural-Sound-165 dataset downloader.

The published archive is a single flat directory of 165 wav files, so
the directory holding a stimulus names no category. Each stimulus takes
its supercategory from the published assignment.

Norman-Haignere et al. publish that assignment with their article: 165
stimuli in 11 categories, assigned by raters. It is read from the
authors' repository at download time, the same act that fetches the
archive, and is not copied here: that repository declares no licence.
"""

import zipfile
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import soundfile as sf

from dnndatasets.audition.natural_sounds_165 import (
    NS165_SUPERCATEGORIES,
    category_of,
    parse_category_labels,
)
from dnndatasets.base import DownloadConfig


def _build_fake_zip(tmp_path, assignment, files_per_super=2):
    """Build an archive shaped like the published one.

    The real archive is a single flat directory of 165 wav files; the
    category of each comes from the assignment its authors published,
    not from a directory name. ``assignment`` maps a category to
    the stimulus names in it, and the labels file read alongside the
    archive is written from it.
    """
    zip_dir = tmp_path / "ns165_zip_root"
    inner_root = zip_dir / "naturalsounds165"
    inner_root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    sr = 20000
    rows = []
    for category, stems in assignment.items():
        for stem in stems[:files_per_super]:
            wav = inner_root / f"{stem}.wav"
            audio = rng.standard_normal(sr * 2).astype(np.float32) * 0.1
            sf.write(str(wav), audio, sr, subtype="PCM_16")
            rows.append(f"{stem},{category}")

    archive = tmp_path / "ns165.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for path in inner_root.rglob("*"):
            zf.write(path, path.relative_to(zip_dir))

    labels = tmp_path / "category_labels.csv"
    labels.write_text("\n".join(rows) + "\n")
    return archive, labels


# Stimulus names as the published assignment spells them, in the
# categories it assigns them to.
FAKE_ASSIGNMENT = {
    "EngSpeech": ["stim12_background_speech", "stim45_conversation"],
    "Music": ["stim28_big_band_music", "stim33_bluegrass"],
    "AniVoc": ["stim116_dog_barking", "stim138_duck_quack"],
}


def test_ns165_offline_unpack_with_local_zip(tmp_path):
    """A local archive unpacks into events, stimuli and citation files."""
    from dnndatasets.audition.natural_sounds_165 import (
        NaturalSounds165Downloader,
        NaturalSounds165SubsetConfig,
    )

    archive, labels = _build_fake_zip(
        tmp_path, FAKE_ASSIGNMENT, files_per_super=2
    )
    output_dir = tmp_path / "out-ns165"

    config = DownloadConfig(
        data_dir=str(tmp_path),
        cache_dir=str(tmp_path / "cache"),
        subset_config=NaturalSounds165SubsetConfig(),
    )
    downloader = NaturalSounds165Downloader(config=config)
    result = downloader.download(
        output_dir=str(output_dir),
        archive_path=str(archive),
        category_labels_path=str(labels),
    )

    dataset_dir = Path(result["dataset_dir"])
    assert (dataset_dir / "dataset_description.json").is_file()

    events_tsv = dataset_dir / "events_all.tsv"
    assert events_tsv.is_file()

    rows = events_tsv.read_text().strip().splitlines()
    assert len(rows) == 1 + 6  # header + the six stimuli
    header = rows[0].split("\t")
    for required in (
        "stim_id",
        "filename",
        "supercategory",
        "duration_s",
        "sample_rate",
        "channels",
    ):
        assert required in header

    wavs = list((dataset_dir / "stimuli").rglob("*.wav"))
    assert len(wavs) == 6  # the six stimuli in the fixture
    assert (
        dataset_dir / "sourcedata" / "citation" / "boilerplate.txt"
    ).is_file()


def test_ns165_offline_filters_by_supercategory(tmp_path):
    """A local archive download keeps only the selected supercategory."""
    from dnndatasets.audition.natural_sounds_165 import (
        NaturalSounds165Downloader,
        NaturalSounds165SubsetConfig,
    )

    archive, labels = _build_fake_zip(
        tmp_path, FAKE_ASSIGNMENT, files_per_super=2
    )
    output_dir = tmp_path / "out-ns165-filtered"

    config = DownloadConfig(
        data_dir=str(tmp_path),
        cache_dir=str(tmp_path / "cache"),
        subset_config=NaturalSounds165SubsetConfig(
            supercategories=["EngSpeech"]
        ),
    )
    downloader = NaturalSounds165Downloader(config=config)
    result = downloader.download(
        output_dir=str(output_dir),
        archive_path=str(archive),
        category_labels_path=str(labels),
    )

    dataset_dir = Path(result["dataset_dir"])
    rows = (dataset_dir / "events_all.tsv").read_text().strip().splitlines()
    assert len(rows) == 1 + 2  # header + 2 EngSpeech stimuli


def _ns165_events_rows(events_tsv: Path) -> list:
    """Read an events file into one dict per row."""
    raw = events_tsv.read_text().strip().splitlines()
    header = raw[0].split("\t")
    return [dict(zip(header, row.split("\t"))) for row in raw[1:]]


@pytest.fixture(scope="module")
def ns165_archive(tmp_path_factory):
    """Download the Natural-Sound-165 archive once per test module."""
    from dnndatasets.audition.natural_sounds_165 import NS165_ARCHIVE_URL
    from dnndatasets.utils import download_file_with_progress

    cache_dir = tmp_path_factory.mktemp("ns165_archive")
    archive_path = cache_dir / "naturalsounds165.zip"
    ok = download_file_with_progress(
        url=NS165_ARCHIVE_URL,
        filepath=archive_path,
        timeout=300,
        chunk_size=8192,
        show_progress=True,
        max_retries=3,
    )
    if not ok or not archive_path.is_file():
        pytest.skip(
            f"Could not download NS-165 archive from {NS165_ARCHIVE_URL}"
        )
    return archive_path


@pytest.fixture(scope="module")
def ns165_supercategories():
    """Return published category names.

    The archive is one flat directory, so there are no directory names
    to discover: every stimulus's category comes from the assignment
    its authors published.
    """
    from dnndatasets.audition.natural_sounds_165 import (
        NS165_SUPERCATEGORIES,
    )

    return list(NS165_SUPERCATEGORIES)


@pytest.mark.integration
@pytest.mark.serial
@pytest.mark.slow
def test_ns165_download_full_set(tmp_path, ns165_archive):
    """A full download writes all 165 stimuli."""
    from dnndatasets.audition.natural_sounds_165 import (
        NaturalSounds165Downloader,
    )

    config = DownloadConfig(
        data_dir=str(tmp_path), cache_dir=str(tmp_path / "cache")
    )
    result = NaturalSounds165Downloader(config=config).download(
        output_dir=str(tmp_path / "out"),
        archive_path=str(ns165_archive),
    )

    dataset_dir = Path(result["dataset_dir"])
    assert (dataset_dir / "events_all.tsv").is_file()
    wavs = list((dataset_dir / "stimuli").rglob("*.wav"))
    assert len(wavs) == 165
    assert result["num_samples"] == 165


@pytest.mark.integration
@pytest.mark.serial
def test_ns165_files_per_supercategory_cap(
    tmp_path, ns165_archive, ns165_supercategories
):
    """Exactly the selected supercategories are kept, and each holds
    the capped file count."""
    from dnndatasets.audition.natural_sounds_165 import (
        NaturalSounds165Downloader,
        NaturalSounds165SubsetConfig,
    )

    cap = 2
    targets = ns165_supercategories[:2]
    config = DownloadConfig(
        data_dir=str(tmp_path),
        cache_dir=str(tmp_path / "cache"),
        subset_config=NaturalSounds165SubsetConfig(
            supercategories=list(targets),
            files_per_supercategory=cap,
        ),
    )
    result = NaturalSounds165Downloader(config=config).download(
        output_dir=str(tmp_path / "out"),
        archive_path=str(ns165_archive),
    )

    dataset_dir = Path(result["dataset_dir"])
    rows = _ns165_events_rows(dataset_dir / "events_all.tsv")
    assert len(rows) == cap * len(targets)
    counts: Dict[str, int] = {}
    for row in rows:
        counts[row["supercategory"]] = counts.get(row["supercategory"], 0) + 1
    assert set(counts) == set(targets)
    assert all(count == cap for count in counts.values())


CSV = (
    "stim28_big_band_music,Music\n"
    "stim33_bluegrass,Music\n"
    "stim11_baby_crying,HumVoc\n"
    "stim116_dog_barking,AniVoc\n"
    "stim102_crumpling_paper,EnvSound\n"
)


def test_a_stimulus_outside_the_assignment_is_reported():
    """A file the published assignment does not cover must not be guessed."""
    labels = parse_category_labels(CSV)

    with pytest.raises(KeyError, match="stim999_unknown"):
        category_of("stim999_unknown.wav", labels)


def test_the_catalogue_reports_how_many_categories_there_are():
    """The catalogue reports eleven classes for Natural-Sounds-165.

    Its 165 sounds were each assigned by listeners to one of eleven
    categories, and those categories are what a selection names.
    """
    from dnndatasets.audition.natural_sounds_165 import (
        NaturalSounds165Downloader,
    )

    info = NaturalSounds165Downloader().info

    assert info.num_classes == len(NS165_SUPERCATEGORIES) == 11
    assert "naturalsounds165" not in NS165_SUPERCATEGORIES
