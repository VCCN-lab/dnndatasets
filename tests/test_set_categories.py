"""Tests for the categories a written set holds.

Every dataset writes its category to the ``category`` column of its
events files, and the stimuli of a category to a directory below
``stimuli/``, after the split where the set has splits. A category
directory need not carry the category's name: ImageNet-1K writes
``class_0001`` for the tench. ``set_categories`` reads both from the
events rows, so each category is reported with the directory its
stimuli are in and how many there are. A set of segment references,
such as VGGSound or AudioSet, holds no stimulus files; each of its
rows is one segment, named by ``source_ref``.
"""

import pytest

from dnndatasets.events import (
    CATEGORY_COLUMN,
    CATEGORY_SEPARATOR,
    set_categories,
)


def _write_events(dataset_dir, name, rows, columns=("stim_file", "category")):
    """Write ``rows`` as the events file ``name`` of ``dataset_dir``."""
    lines = ["\t".join(columns)]
    lines += ["\t".join(row) for row in rows]
    (dataset_dir / name).write_text("\n".join(lines) + "\n")


def test_the_category_column_and_separator():
    """Categories are read from ``category``, several per row joined
    with ``;``."""
    assert CATEGORY_COLUMN == "category"
    assert CATEGORY_SEPARATOR == ";"


def test_a_set_with_splits_reports_category_directory_and_count(tmp_path):
    """A category directory below a split is named without the split,
    and its stimuli are counted across the splits."""
    _write_events(
        tmp_path,
        "events_train.tsv",
        [
            ("stimuli/train/class_0001/a.jpg", "tench"),
            ("stimuli/train/class_0001/b.jpg", "tench"),
            ("stimuli/train/class_0002/c.jpg", "goldfish"),
        ],
    )
    _write_events(
        tmp_path,
        "events_validation.tsv",
        [("stimuli/validation/class_0001/d.jpg", "tench")],
    )

    assert set_categories(tmp_path) == [
        {"category": "goldfish", "directory": "class_0002", "stimuli": 1},
        {"category": "tench", "directory": "class_0001", "stimuli": 3},
    ]


def test_a_directory_not_named_after_a_split_is_kept(tmp_path):
    """Where the stimuli sit by category directly below ``stimuli/``,
    the first directory is the category's, whatever the events file's
    split."""
    _write_events(
        tmp_path,
        "events_fold-1.tsv",
        [("stimuli/dog/1-100.wav", "dog")],
    )

    assert set_categories(tmp_path) == [
        {"category": "dog", "directory": "dog", "stimuli": 1},
    ]


def test_stimuli_directly_below_stimuli_have_no_directory(tmp_path):
    """A set keeping its stimuli in ``stimuli/`` itself reports an
    empty directory."""
    _write_events(
        tmp_path,
        "events.tsv",
        [("stimuli/0_1.png", "0"), ("stimuli/0_2.png", "0")],
    )

    assert set_categories(tmp_path) == [
        {"category": "0", "directory": "", "stimuli": 2},
    ]


def test_a_stimulus_with_several_categories_counts_for_each(tmp_path):
    """A multi-label row adds its stimulus to each of its categories."""
    _write_events(
        tmp_path,
        "events_dev.tsv",
        [
            ("stimuli/dev/a.wav", f"Bark{CATEGORY_SEPARATOR}Dog"),
            ("stimuli/dev/b.wav", "Dog"),
        ],
    )

    assert set_categories(tmp_path) == [
        {"category": "Bark", "directory": "", "stimuli": 1},
        {"category": "Dog", "directory": "", "stimuli": 2},
    ]


def test_a_stimulus_listed_by_two_events_files_counts_once(tmp_path):
    """A stimulus named by a fold's events file and again by a
    combined training file is one stimulus."""
    _write_events(
        tmp_path, "events_fold-1.tsv", [("stimuli/dog/1.wav", "dog")]
    )
    _write_events(
        tmp_path,
        "events_train_folds-1234.tsv",
        [("stimuli/dog/1.wav", "dog")],
    )

    assert set_categories(tmp_path) == [
        {"category": "dog", "directory": "dog", "stimuli": 1},
    ]


def test_a_set_without_events_has_no_categories(tmp_path):
    """A directory holding no events file reports no categories."""
    assert set_categories(tmp_path) == []


def test_a_set_without_a_category_column_is_refused(tmp_path):
    """A set written before the ``category`` column existed raises a
    ``ValueError`` naming the column and the events file."""
    _write_events(
        tmp_path,
        "events_train.tsv",
        [("stimuli/train/class_0001/a.jpg", "tench")],
        columns=("stim_file", "class_name"),
    )

    with pytest.raises(ValueError, match="category.*events_train.tsv"):
        set_categories(tmp_path)


def test_an_index_set_counts_its_segments(tmp_path):
    """A set of segment references holds no stimulus files: each row
    counts as one segment of each of its categories, named by its
    ``source_ref``, with an empty directory."""
    _write_events(
        tmp_path,
        "events_eval.tsv",
        [
            ("vid-a@0.000-10.000", f"Music{CATEGORY_SEPARATOR}Speech"),
            ("vid-b@30.000-40.000", "Music"),
        ],
        columns=("source_ref", "category"),
    )

    assert set_categories(tmp_path) == [
        {"category": "Music", "directory": "", "stimuli": 2},
        {"category": "Speech", "directory": "", "stimuli": 1},
    ]


def test_a_segment_listed_by_two_events_files_counts_once(tmp_path):
    """A segment named by two events files of an index set is one
    segment."""
    for name in ("events_balanced_train.tsv", "events_unbalanced_train.tsv"):
        _write_events(
            tmp_path,
            name,
            [("vid-a@0.000-10.000", "Music")],
            columns=("source_ref", "category"),
        )

    assert set_categories(tmp_path) == [
        {"category": "Music", "directory": "", "stimuli": 1},
    ]


def test_rows_naming_neither_a_stimulus_nor_a_segment_are_refused(tmp_path):
    """An events file with neither ``stim_file`` nor ``source_ref``
    raises a ``ValueError`` naming both columns and the file."""
    _write_events(
        tmp_path,
        "events_train.tsv",
        [("a", "tench")],
        columns=("identifier", "category"),
    )

    with pytest.raises(
        ValueError, match="stim_file.*source_ref.*events_train.tsv"
    ):
        set_categories(tmp_path)
