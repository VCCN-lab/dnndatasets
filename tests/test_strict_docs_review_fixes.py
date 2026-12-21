"""Selections, directory names and leftovers found by the docs review.

An FSD50K ``files_per_category`` caps the kept categories, counting
only kept labels. The DigiFace archive fetch passes the configured
``show_progress``. A streaming download is named the same before and
after ``download()`` runs. An AudioSet request gives quotas only to
the requested classes. AudioSet and VGGSound leave no ``_fetched/``
copy in the finished set. ImageNet-1K is declared gated on a Hugging
Face token, and a configured ``auth_token`` reaches every load.
"""

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from dnndatasets.access import AccessRequirement
from dnndatasets.audition import audioset, fsd50k, vggsound
from dnndatasets.audition.audioset import (
    AudioSetDownloader,
    AudioSetSubsetConfig,
    SegmentRow,
    select_segments,
)
from dnndatasets.audition.fsd50k import Fsd50kDownloader, Fsd50kSubsetConfig
from dnndatasets.audition.vggsound import (
    VggsoundDownloader,
    VggsoundSubsetConfig,
)
from dnndatasets.base import DownloadConfig
from dnndatasets.vision.digiface1m5 import DigiFace1M5Downloader
from dnndatasets.vision.digiface1m72 import (
    DigiFace1M72Downloader,
    DigiFace1M72SubsetConfig,
)
from dnndatasets.vision.food101 import Food101Downloader
from dnndatasets.vision.imagenet1k import ImageNet1KDownloader

SPEECH = "/m/09x0r"
MUSIC = "/m/04rlf"
DOG = "/m/0bt9lr"


class _Stopped(Exception):
    """Raised by a stand-in to end a download once it has been seen."""


# FSD50K files_per_category.


def _fsd50k_sources(directory, clips):
    """Write an eval ground truth and a silent clip for each entry.

    ``clips`` maps each clip name to its labels.
    """
    truth_dir = directory / "ground_truth"
    truth_dir.mkdir()
    with open(truth_dir / "eval.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fname", "labels", "mids"])
        for name, labels in clips.items():
            writer.writerow([name, ",".join(labels), ""])
    audio_dir = directory / "audio"
    audio_dir.mkdir()
    for name in clips:
        sf.write(
            audio_dir / f"{name}.wav",
            np.zeros(800, dtype=np.float32),
            8000,
            subtype="PCM_16",
        )
    return truth_dir, audio_dir


@pytest.fixture
def fsd50k_write(tmp_path, monkeypatch):
    """Write the eval split of some clips, returning what was counted.

    Called with the clips, the kept categories and
    ``files_per_category``; returns the clips written and the count
    of each category.
    """

    def write(clips, kept, files_per_category):
        """Write ``clips`` keeping ``kept``, capped per category."""
        truth_dir, audio_dir = _fsd50k_sources(tmp_path, clips)
        monkeypatch.setattr(
            fsd50k, "_ensure_audio", lambda *args, **kwargs: audio_dir
        )
        subset_config = Fsd50kSubsetConfig(
            splits=["eval"], files_per_category=files_per_category
        )
        config = DownloadConfig(
            data_dir=str(tmp_path),
            subset_config=subset_config,
            verbose=False,
        )
        dataset_dir = tmp_path / "ds-fsd50k"
        (dataset_dir / "stimuli").mkdir(parents=True)
        counts, written = {}, {}
        Fsd50kDownloader(config=config)._write_split_events(
            None,
            tmp_path / "cache",
            config,
            counts,
            dataset_dir,
            kept,
            dataset_dir / "stimuli",
            subset_config,
            truth_dir,
            written,
        )
        return written, counts

    return write


def test_a_kept_fsd50k_category_is_capped_whatever_else_its_clips_carry(
    fsd50k_write,
):
    """Five clips carry Bark, each with a label outside the selection
    that no other clip carries. A cap of three keeps three of them,
    and three of the three Meow clips."""
    clips = {f"b{index}": ["Bark", f"Other{index}"] for index in range(5)}
    clips.update({f"m{index}": ["Meow"] for index in range(3)})

    written, counts = fsd50k_write(clips, {"Bark", "Meow"}, 3)

    assert written == {"eval": 6}
    assert counts["Bark"] == 3
    assert counts["Meow"] == 3


def test_only_kept_fsd50k_labels_count_toward_the_cap(fsd50k_write):
    """A label outside the selection is not counted, so the counts
    name the kept categories only."""
    clips = {
        "c1": ["Bark", "Dog", "Animal"],
        "c2": ["Bark", "Animal"],
        "c3": ["Meow", "Cat", "Animal"],
        "c4": ["Meow", "Cat"],
    }

    written, counts = fsd50k_write(clips, {"Bark", "Meow"}, 2)

    assert written == {"eval": 4}
    assert counts == {"Bark": 2, "Meow": 2}


def test_a_clip_carrying_two_kept_fsd50k_labels_counts_for_both(
    fsd50k_write,
):
    """Bark is full when the clip shared with Meow arrives, and Meow
    is not, so the clip is kept and Bark ends one above the cap. A
    category ends above the cap only through such a shared clip."""
    clips = {
        "c1": ["Bark"],
        "c2": ["Bark"],
        "c3": ["Bark", "Meow"],
        "c4": ["Meow"],
        "c5": ["Meow"],
        "c6": ["Bark"],
    }

    written, counts = fsd50k_write(clips, {"Bark", "Meow"}, 2)

    assert written == {"eval": 4}
    assert counts == {"Bark": 3, "Meow": 2}


def test_with_no_fsd50k_category_kept_every_label_counts(fsd50k_write):
    """With no categories kept, every label of a clip is counted, and
    a clip is refused once all of its labels are at the cap."""
    clips = {
        "c1": ["Bark", "Dog"],
        "c2": ["Bark", "Cat"],
        "c3": ["Bark", "Dog"],
    }

    written, counts = fsd50k_write(clips, None, 1)

    assert written == {"eval": 2}
    assert counts == {"Bark": 2, "Dog": 1, "Cat": 1}


# DigiFace progress bars.


def _recording_download(calls):
    """A download helper that records its keyword arguments."""

    def download(url, path, **kwargs):
        """Record the call and write a placeholder archive."""
        calls.append(kwargs)
        path.write_bytes(b"archive")
        return True

    return download


def _digiface_downloader(release, data_dir, shown):
    """A DigiFace downloader of ``release`` showing progress or not."""
    if release == "1m5":
        return DigiFace1M5Downloader(
            config=DownloadConfig(
                data_dir=str(data_dir),
                show_progress=shown,
                verbose=False,
            )
        )
    return DigiFace1M72Downloader(
        config=DownloadConfig(
            data_dir=str(data_dir),
            show_progress=shown,
            verbose=False,
            subset_config=DigiFace1M72SubsetConfig(
                num_identities=500, random_seed=0
            ),
        )
    )


@pytest.mark.parametrize("release", ["1m5", "1m72"])
@pytest.mark.parametrize("shown", [True, False])
def test_digiface_archives_are_fetched_showing_progress_as_configured(
    tmp_path, release, shown
):
    """Each archive is fetched with the ``show_progress`` the
    download configuration names."""
    downloader = _digiface_downloader(release, tmp_path, shown)
    calls = []

    downloader._fetch_archives(
        downloader.get_download_urls(), tmp_path, _recording_download(calls)
    )

    assert calls
    assert [kwargs.get("show_progress") for kwargs in calls] == (
        [shown] * len(calls)
    )


# Streaming directory names.


def _imagenet_downloader(data_dir):
    """An ImageNet-1K downloader with nothing but a data directory."""
    return ImageNet1KDownloader(
        config=DownloadConfig(
            data_dir=str(data_dir),
            cache_dir=str(data_dir / "cache"),
            verbose=False,
        )
    )


def _imagenet_written_dir(downloader, monkeypatch):
    """The directory ``download()`` writes, stopped before reading.

    The read is replaced by a stand-in that records the stimuli
    directory it is handed and stops the download.
    """
    seen = []

    def plan(self, subset_config, splits, cache_dir, stimuli_dir):
        """Record the stimuli directory, then stop."""
        seen.append(stimuli_dir.parent)
        raise _Stopped()

    monkeypatch.setattr(ImageNet1KDownloader, "_plan_download", plan)
    with pytest.raises(_Stopped):
        downloader.download()
    return seen[0]


def test_imagenet1k_is_named_as_a_stream_before_download(
    tmp_path, monkeypatch
):
    """ImageNet-1K streams by default, so the directory named before
    any download carries ``_stream`` and is the one written."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    downloader = _imagenet_downloader(tmp_path)

    before = downloader.get_dataset_dir()
    written = _imagenet_written_dir(downloader, monkeypatch)

    assert "stream" in before.name.split("_")
    assert written == before


def test_imagenet1k_finds_its_own_set_before_download(tmp_path, monkeypatch):
    """A fresh default downloader reports the set a default download
    wrote as present, which is what the CLI asks before downloading."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    written = _imagenet_written_dir(
        _imagenet_downloader(tmp_path), monkeypatch
    )
    (written / "dataset_description.json").write_text("{}")

    fresh = _imagenet_downloader(tmp_path)

    assert fresh.get_dataset_dir() == written
    assert fresh.is_downloaded()


def test_food101_asked_to_stream_is_named_as_a_stream_before_download(
    tmp_path, monkeypatch
):
    """Food-101 asked for ``mode="stream"`` is named with ``_stream``
    before any download, and that is the directory written."""
    downloader = Food101Downloader(
        config=DownloadConfig(
            data_dir=str(tmp_path), mode="stream", verbose=False
        )
    )
    seen = []

    def write(self, subset_config, selected_categories):
        """Record the directory the write would use, then stop."""
        seen.append(self.get_dataset_dir())
        raise _Stopped()

    monkeypatch.setattr(Food101Downloader, "_download_selected", write)

    before = downloader.get_dataset_dir()
    with pytest.raises(_Stopped):
        downloader.download()

    assert "stream" in before.name.split("_")
    assert seen == [before]


# AudioSet quotas.


def test_an_audioset_class_only_co_occurring_gets_no_quota():
    """Five segments carry Speech and one of them also Music. Asking
    for five Speech segments is met, although Music labels only one."""
    rows = [SegmentRow("m", 0.0, 10.0, [MUSIC, SPEECH])] + [
        SegmentRow(f"s{index}", 0.0, 10.0, [SPEECH]) for index in range(4)
    ]

    kept = select_segments(rows, categories=[SPEECH], files_per_category=5)

    assert [row.video_id for row in kept] == ["m", "s0", "s1", "s2", "s3"]


def test_an_audioset_class_only_co_occurring_caps_nothing():
    """Speech and Dog are requested, one each. Music labels the
    first segment of both, and does not refuse the Dog segment."""
    rows = [
        SegmentRow("a", 0.0, 10.0, [SPEECH, MUSIC]),
        SegmentRow("b", 0.0, 10.0, [DOG, MUSIC]),
        SegmentRow("c", 0.0, 10.0, [SPEECH]),
    ]

    kept = select_segments(
        rows, categories=[SPEECH, DOG], files_per_category=1
    )

    assert [row.video_id for row in kept] == ["a", "b"]


def test_a_requested_audioset_class_holding_too_few_is_refused():
    """A requested class labelling fewer segments than
    ``files_per_category`` raises."""
    rows = [SegmentRow(f"s{index}", 0.0, 10.0, [SPEECH]) for index in range(3)]

    with pytest.raises(ValueError, match="files_per_category"):
        select_segments(rows, categories=[SPEECH], files_per_category=4)


# Fetched copies.

_AUDIOSET_FILES = {
    "eval_segments.csv": (
        "# Segments csv created Sun Mar  5 10:54:25 2017\n"
        "# num_ytids=2, num_segs=2, num_unique_labels=2, "
        "num_positive_labels=3\n"
        "# YTID, start_seconds, end_seconds, positive_labels\n"
        f'aaa, 0.000, 10.000, "{SPEECH},{MUSIC}"\n'
        f'bbb, 30.000, 40.000, "{SPEECH}"\n'
    ),
    "class_labels_indices.csv": (
        "index,mid,display_name\n"
        f'0,{SPEECH},"Speech"\n'
        f'1,{MUSIC},"Music"\n'
    ),
    "ontology.json": "[]",
}

_VGGSOUND_CSV = (
    "---g-f_I2yQ,1,people marching,test\n"
    "--0PQM4-hqg,30,waterfall burbling,train\n"
)


def _fake_audioset_fetch(url, target):
    """Write the published file ``target`` names."""
    target.write_text(_AUDIOSET_FILES[target.name], encoding="utf-8")


def _fake_vggsound_fetch(url, filepath, **kwargs):
    """Write a two-row index."""
    filepath.write_text(_VGGSOUND_CSV, encoding="utf-8")
    return True


def test_a_finished_audioset_set_holds_no_fetched_copy(tmp_path, monkeypatch):
    """The published files are kept under ``sourcedata/audioset/``
    and the scratch copies they were fetched into are gone."""
    monkeypatch.setattr(audioset, "_fetch", _fake_audioset_fetch)
    downloader = AudioSetDownloader(
        config=DownloadConfig(
            data_dir=str(tmp_path),
            verbose=False,
            subset_config=AudioSetSubsetConfig(),
        )
    )

    dataset_dir = Path(downloader.download()["dataset_dir"])

    sourcedata = dataset_dir / "sourcedata" / "audioset"
    assert not list(dataset_dir.rglob("_fetched"))
    for name in _AUDIOSET_FILES:
        assert (sourcedata / name).is_file()
    assert (dataset_dir / "events_eval.tsv").is_file()


def test_a_finished_vggsound_set_holds_no_fetched_copy(tmp_path, monkeypatch):
    """The index is kept under ``sourcedata/vggsound/`` and the scratch
    copy it was fetched into is gone."""
    monkeypatch.setattr(
        vggsound, "download_file_with_progress", _fake_vggsound_fetch
    )
    downloader = VggsoundDownloader(
        config=DownloadConfig(
            data_dir=str(tmp_path),
            verbose=False,
            subset_config=VggsoundSubsetConfig(),
        )
    )

    dataset_dir = Path(downloader.download()["dataset_dir"])

    assert not list(dataset_dir.rglob("_fetched"))
    assert (dataset_dir / "sourcedata" / "vggsound" / "vggsound.csv").is_file()
    assert (dataset_dir / "events_train.tsv").is_file()


# ImageNet-1K access.

_HUB_TOKEN = "hf_not_a_real_token"


def _imagenet_hub_reads(tmp_path, monkeypatch, auth_token):
    """The keyword arguments of every Hugging Face load ImageNet-1K makes.

    The class names are read twice, and a split is opened once as a
    stream and once in bulk, against a stand-in hub.
    """
    import datasets

    from dnndatasets import base

    calls = []
    handle = SimpleNamespace(
        features={"label": SimpleNamespace(names=["tench"])}
    )

    def load(*args, **kwargs):
        """Record the load arguments and return the stand-in handle."""
        calls.append(kwargs)
        return handle

    monkeypatch.setattr(datasets, "load_dataset", load)
    monkeypatch.setattr(base, "resolve_revision", lambda *args: "c0ffee")
    downloader = ImageNet1KDownloader(
        config=DownloadConfig(
            data_dir=str(tmp_path), auth_token=auth_token, verbose=False
        )
    )
    downloader.get_category_names()
    downloader._load_class_names_and_synsets()
    for streaming in (True, False):
        downloader._load_split(
            "train", SimpleNamespace(streaming=streaming, cache_dir=tmp_path)
        )
    return calls


def test_imagenet1k_is_declared_gated_on_a_hub_token():
    """ImageNet-1K names ``auth_token`` as its credential, and its
    instructions name ``HF_TOKEN``."""
    access = ImageNet1KDownloader().info.access

    assert isinstance(access, AccessRequirement)
    assert access.credential == "auth_token"
    assert "HF_TOKEN" in access.instructions


def test_a_configured_hub_token_reaches_every_imagenet1k_load(
    tmp_path, monkeypatch
):
    """``auth_token`` is passed as the token of every load."""
    calls = _imagenet_hub_reads(tmp_path, monkeypatch, _HUB_TOKEN)

    assert len(calls) == 4
    assert [kwargs.get("token") for kwargs in calls] == [_HUB_TOKEN] * 4


def test_an_unset_hub_token_passes_no_token(tmp_path, monkeypatch):
    """With no ``auth_token`` no token is passed, so the hub library
    reads ``HF_TOKEN`` as it does by default."""
    calls = _imagenet_hub_reads(tmp_path, monkeypatch, None)

    assert len(calls) == 4
    assert [kwargs.get("token") for kwargs in calls] == [None] * 4
