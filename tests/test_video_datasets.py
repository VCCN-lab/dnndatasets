"""Tests for the video datasets read from remote zip archives.

HMDB51 and UCF101 are published as single zip archives of AVI clips in
class directories: ``<class>/<clip>.avi`` for HMDB51 and
``UCF-101/<class>/<clip>.avi`` for UCF101. Both are read by byte range,
so selecting a few classes transfers only the selected clips of the
2.1 GB and 7 GB archives.

Selection is exercised against entry names. Both archives are held in
Hugging Face repositories, so the revision a download reads and
records is exercised by downloads against a stand-in Hub and archive.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from dnndatasets.base import DownloadConfig
from dnndatasets.builtin import register_builtin_datasets
from dnndatasets.registry import create_dataset_downloader
from dnndatasets.video.archive import class_of, select_clips

HMDB51_NAMES = [
    "throw/clip_a.avi",
    "throw/clip_b.avi",
    "wave/clip_c.avi",
    "wave/clip_d.avi",
    "wave/clip_e.avi",
    "smile/clip_f.avi",
]
UCF101_NAMES = [
    "UCF-101/Archery/v_Archery_g01_c01.avi",
    "UCF-101/Archery/v_Archery_g01_c02.avi",
    "UCF-101/Bowling/v_Bowling_g02_c01.avi",
]


def test_the_class_is_the_directory_holding_the_clip():
    """A clip's class is the name of the directory holding it, below a
    prefix where one is given; entries outside the class-directory
    layout have no class."""
    assert class_of("throw/clip_a.avi", prefix=None) == "throw"
    assert (
        class_of("UCF-101/Archery/v_Archery_g01_c01.avi", prefix="UCF-101")
        == "Archery"
    )
    assert class_of("hmdb51_org/", prefix=None) is None
    assert class_of("notes.txt", prefix=None) is None
    assert class_of("UCF-101/stray.avi", prefix="UCF-101") is None


def test_named_classes_select_only_their_clips():
    """Naming a class selects every clip in it and nothing else."""
    selected = select_clips(HMDB51_NAMES, prefix=None, classes=["wave"])

    assert selected == [
        "wave/clip_c.avi",
        "wave/clip_d.avi",
        "wave/clip_e.avi",
    ]


def test_clips_per_class_caps_each_class():
    """A per-class cap keeps one clip from each of the three classes."""
    selected = select_clips(HMDB51_NAMES, prefix=None, clips_per_class=1)

    assert len(selected) == 3
    assert len({class_of(name, None) for name in selected}) == 3


def test_a_class_count_is_reproducible_under_a_seed():
    """A class count selects the same classes under one seed."""
    first = select_clips(
        HMDB51_NAMES, prefix=None, num_classes=2, random_seed=42
    )
    again = select_clips(
        HMDB51_NAMES, prefix=None, num_classes=2, random_seed=42
    )

    assert first == again
    assert len({class_of(name, None) for name in first}) == 2


def test_an_unknown_class_is_reported():
    """Naming a class the archive lacks raises ValueError naming it."""
    with pytest.raises(ValueError, match="cartwheel"):
        select_clips(HMDB51_NAMES, prefix=None, classes=["cartwheel"])


def test_asking_for_more_classes_than_exist_is_reported():
    """Asking for more classes than the archive holds raises ValueError."""
    with pytest.raises(ValueError, match="99"):
        select_clips(HMDB51_NAMES, prefix=None, num_classes=99)


def test_coercing_a_generic_configuration_keeps_the_seed_default():
    """``VideoZipSubsetConfig`` declares ``random_seed = 42``, and a
    generic ``SubsetConfig`` declares it ``None``.

    ``getattr`` answers the attribute whenever it exists, so a field
    declared ``None`` never reaches a ``getattr`` default. The coercion
    keeps the class's own 42, so the clip draw is seeded. The unset
    case is told apart with ``is None``, so a seed of zero, a seed
    like any other, is kept.
    """
    from dnndatasets.base import DownloadConfig, SubsetConfig
    from dnndatasets.video.zip_video import VideoZipSubsetConfig

    generic = SubsetConfig(files_per_category=2)
    zero = SubsetConfig(files_per_category=2, random_seed=0)
    assert generic.random_seed is None
    assert VideoZipSubsetConfig().random_seed == 42

    register_builtin_datasets()
    unseeded = create_dataset_downloader(
        "hmdb51", config=DownloadConfig(subset_config=generic)
    )
    seeded = create_dataset_downloader(
        "hmdb51", config=DownloadConfig(subset_config=zero)
    )

    assert unseeded._subset().random_seed == 42
    assert seeded._subset().random_seed == 0


_VIDEO_HEAD = "2222222222222222222222222222222222222222"

#: The repository each archive is read from, its file, and its entries.
_ARCHIVES = {
    "hmdb51": ("innat/HMDB51", "hmdb51_org.zip", HMDB51_NAMES),
    "ucf101": ("quchenyuan/UCF101-ZIP", "UCF-101.zip", UCF101_NAMES),
}


class _FakeArchive:
    """What the downloader reads of a remote zip archive."""

    def __init__(self, names):
        """Hold one entry per given name."""
        self._entries = [SimpleNamespace(name=name) for name in names]

    def entries(self):
        """Return the archive's entries."""
        return self._entries

    def read(self, entry):
        """Return placeholder clip bytes."""
        return b"clip"


@pytest.fixture
def video_hub(monkeypatch, hub_api):
    """Stand in for the Hub and the archive, recording each URL read."""
    import dnndatasets.video.zip_video as zip_video

    read = SimpleNamespace(urls=[], names=[])

    def fetcher(url, *args, **kwargs):
        """Record the URL and return no fetcher."""
        read.urls.append(url)
        return None

    def size(url, *args, **kwargs):
        """Record the URL and report a size of zero."""
        read.urls.append(url)
        return 0

    hub_api(_VIDEO_HEAD)
    monkeypatch.setattr(zip_video, "http_range_fetcher", fetcher)
    monkeypatch.setattr(zip_video, "remote_size", size)
    monkeypatch.setattr(
        zip_video,
        "RemoteZip",
        lambda fetch, size: _FakeArchive(read.names),
    )
    return read


def _download_video(name, video_hub, tmp_path):
    """Download two clips against the stand-in and read their record."""
    from dnndatasets.video.hmdb51 import Hmdb51SubsetConfig
    from dnndatasets.video.ucf101 import Ucf101SubsetConfig

    subset_config = {
        "hmdb51": Hmdb51SubsetConfig,
        "ucf101": Ucf101SubsetConfig,
    }[name]
    video_hub.names.extend(_ARCHIVES[name][2])
    result = create_dataset_downloader(
        name,
        config=DownloadConfig(
            data_dir=str(tmp_path),
            subset_config=subset_config(num_classes=2, clips_per_class=1),
            verbose=False,
        ),
    ).download()
    description = Path(result["dataset_dir"]) / "dataset_description.json"
    return json.loads(description.read_text())


def _archive_url(name, revision):
    """The address of an archive at one revision of its repository."""
    repo_id, archive, _ = _ARCHIVES[name]
    return (
        f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/"
        f"{archive}"
    )


@pytest.mark.parametrize("name", ["ucf101"])
def test_a_video_set_records_the_revision_it_read(name, video_hub, tmp_path):
    """Every archive URL read names the resolved revision, and the set
    records the repository and that revision."""
    description = _download_video(name, video_hub, tmp_path)

    assert video_hub.urls
    assert set(video_hub.urls) == {_archive_url(name, _VIDEO_HEAD)}
    assert description.get("SourceVersion") == {
        "RepoId": _ARCHIVES[name][0],
        "Revision": _VIDEO_HEAD,
        "RepoType": "dataset",
        "Host": "https://huggingface.co",
    }


def test_a_set_under_custom_terms_names_them(video_hub, tmp_path):
    """UCF101 has no SPDX identifier, so its set states the terms it is
    distributed under, without a BIDSVersion."""
    description = _download_video("ucf101", video_hub, tmp_path)

    assert description["License"] == "Research use; see the UCF101 terms"
    assert "BIDSVersion" not in description
