"""Tests for the layout and quota a multi-label audio set needs.

Most datasets here give an item exactly one category, which is what
lets them write ``stimuli/<split>/<class>/`` and name the class in the
path. FSD50K cannot: a clip carries several labels at once, so there is
no single directory it belongs in, and it writes
``stimuli/<split>/<file>`` with the labels in the events file.

``test_audition_esc50.py`` covers the per-class shape; these cover
the flat one, which AudioSet shares as a multi-label source.

Three rules, each of which can be got wrong independently:

- the path carries no class, because there is no single class;
- a clip kept for one of its labels keeps **all** of them, since a
  truncated label set disagrees with the audio it describes;
- a per-category cap counts a clip against every label it carries, and
  keeps it while any one of those categories still has room.
"""

import csv
import io

import numpy as np
import pytest
import soundfile as sf

from dnndatasets.audition import fsd50k
from dnndatasets.audition.fsd50k import (
    Fsd50kSubsetConfig,
    _labels_to_events_value,
    _parse_ground_truth,
    _within_file_cap,
)
from dnndatasets.base import DownloadConfig
from dnndatasets.events import CATEGORY_SEPARATOR


@pytest.fixture
def clip_bytes():
    """The bytes of a short silent WAV clip."""
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(1600, dtype="float32"), 16000, format="WAV")
    return buffer.getvalue()


def _write_truth(path, rows, with_split):
    """An FSD50K ground-truth CSV, as the publisher formats one."""
    columns = ["fname", "labels"] + (["split"] if with_split else [])
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_labels_survive_the_round_trip(tmp_path):
    """The events value must read back as several labels, not one:
    deepfunc's BidsAudioDataset splits a multi-label column on ';'."""
    truth = tmp_path / "eval.csv"
    _write_truth(
        truth, [{"fname": "1", "labels": "Bark,Dog,Animal"}], with_split=False
    )

    labels = _parse_ground_truth(truth)["1"]

    assert labels == ["Bark", "Dog", "Animal"]
    # Rejoining with a comma would read back as a single label.
    assert _labels_to_events_value(labels) != "Bark,Dog,Animal"
    assert _labels_to_events_value(labels).count(fsd50k._EVENTS_LABEL_SEP) == 2
    assert _labels_to_events_value(labels) == "Bark;Dog;Animal"


def test_no_cap_keeps_everything():
    """Without a per-category cap every clip is kept and nothing is counted."""
    counts = {}

    assert _within_file_cap(["Dog"], Fsd50kSubsetConfig(), counts)
    assert counts == {}, "nothing to count when there is no cap"


def test_a_clip_counts_against_every_label_it_carries():
    """A kept clip adds one to the count of each of its labels."""
    counts = {}
    config = Fsd50kSubsetConfig(files_per_category=1)

    assert _within_file_cap(["Bark", "Dog", "Animal"], config, counts)

    assert counts == {"Bark": 1, "Dog": 1, "Animal": 1}


def test_a_clip_is_kept_while_any_of_its_categories_has_room():
    """A multi-label clip cannot be refused for one full category.

    Refusing it would drop audio that a second, unfilled category still
    needs; admitting it is what keeps every requested category fillable.
    """
    config = Fsd50kSubsetConfig(files_per_category=1)
    counts = {"Dog": 1}

    assert _within_file_cap(["Dog", "Siren"], config, counts)
    assert counts["Siren"] == 1


def test_a_clip_is_refused_once_all_its_categories_are_full():
    """A clip whose every category is full is refused without using quota."""
    config = Fsd50kSubsetConfig(files_per_category=1)
    counts = {"Dog": 1, "Siren": 1}

    assert not _within_file_cap(["Dog", "Siren"], config, counts)
    assert counts == {"Dog": 1, "Siren": 1}, "a refusal must not consume quota"


def test_the_path_carries_no_class_and_the_labels_stay_whole(
    monkeypatch, tmp_path, clip_bytes
):
    """The flat shape, and the full label set, from one real build.

    ``kept_categories`` selects only ``Siren``, so a clip labelled
    ``Dog,Siren`` is kept for one label and must still record both.
    """
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    for name in ("one.wav", "two.wav"):
        (audio_dir / name).write_bytes(clip_bytes)

    truth_dir = tmp_path / "truth"
    truth_dir.mkdir()
    _write_truth(
        truth_dir / "eval.csv",
        [
            {"fname": "one", "labels": "Dog,Siren"},
            {"fname": "two", "labels": "Speech"},
        ],
        with_split=False,
    )

    monkeypatch.setattr(fsd50k, "_ensure_audio", lambda *a, **k: audio_dir)

    dataset_dir = tmp_path / "ds-fsd50k"
    stimuli_dir = dataset_dir / "stimuli"
    stimuli_dir.mkdir(parents=True)

    events = fsd50k._build_split(
        "eval",
        truth_dir,
        tmp_path / "cache",
        DownloadConfig(data_dir=tmp_path),
        None,
        dataset_dir,
        stimuli_dir,
        {"Siren"},
        Fsd50kSubsetConfig(),
        {},
    )

    assert len(events) == 1, "only the clip carrying Siren is kept"
    row = events[0]

    # No class directory: a clip with two labels belongs in neither.
    assert row["stim_file"] == "stimuli/eval/one.wav"

    # Kept for Siren, but Dog is part of what the audio is.
    assert set(row["category"].split(CATEGORY_SEPARATOR)) == {
        "Dog",
        "Siren",
    }
