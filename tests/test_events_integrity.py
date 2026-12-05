"""Checking that a set holds the stimuli its events name.

A download writes an events row for every stimulus it wrote, so the
two agree when nothing goes wrong. ``verify_manifest`` checksums the
files that exist and cannot see a row with no file, so
``absent_stimuli`` lists the rows whose file is missing and
``verify_events`` raises when there are any.
"""

import csv

import pytest

from dnndatasets.events import absent_stimuli, verify_events


def _set(root, rows, write=True):
    """A stimulus set holding those rows, and optionally the files."""
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "events_train.tsv", "w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["stim_file", "source_ref"],
            delimiter="\t",
        )
        writer.writeheader()
        for name in rows:
            writer.writerow({"stim_file": name, "source_ref": f"train:{name}"})
    if write:
        for name in rows:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"jpeg")
    return root


def test_a_whole_set_names_nothing_absent(tmp_path):
    """A set holding every file its rows name lists nothing as absent
    and passes verification."""
    found = _set(tmp_path / "set", ["stimuli/a/1.jpg", "stimuli/a/2.jpg"])

    assert absent_stimuli(found) == []
    assert verify_events(found) is None


def test_every_split_is_checked(tmp_path):
    """A set holds one events file per split, and a reader follows
    all of them."""
    found = _set(tmp_path / "set", ["stimuli/a/1.jpg"])
    with open(found / "events_validation.tsv", "w", newline="") as h:
        writer = csv.DictWriter(
            h, fieldnames=["stim_file", "source_ref"], delimiter="\t"
        )
        writer.writeheader()
        writer.writerow({"stim_file": "stimuli/b/1.jpg", "source_ref": "v:1"})

    assert absent_stimuli(found) == ["stimuli/b/1.jpg"]


def test_a_set_with_no_events_names_nothing(tmp_path):
    """A directory holding no events names no stimuli, which is a
    different thing from naming stimuli that are missing."""
    empty = tmp_path / "set"
    empty.mkdir()

    assert absent_stimuli(empty) == []


def test_a_set_missing_stimuli_is_refused(tmp_path):
    """A set missing files raises with the count of absent stimuli,
    and the error names a stimulus that is missing."""
    found = _set(tmp_path / "set", [f"stimuli/a/{n}.jpg" for n in range(4)])
    (found / "stimuli/a/0.jpg").unlink()
    (found / "stimuli/a/2.jpg").unlink()

    with pytest.raises(ValueError, match="2 of 4") as refused:
        verify_events(found)

    message = str(refused.value)
    assert "stimuli/a/0.jpg" in message or "stimuli/a/2.jpg" in message
