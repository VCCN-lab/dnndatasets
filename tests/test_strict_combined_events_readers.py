"""Tests for reading a set whose only events file is ``events.tsv``.

A set written without splits (THINGS, DigiFace) records its stimuli in
``events.tsv``. The stimulus check and the duplicate search read it
the same way they read ``events_<split>.tsv``, and a set holding it
beside ``events_all.tsv`` is refused.
"""

import csv

import pytest
from PIL import Image

from dnndatasets.checksums import write_manifest

STIMULI = ["stimuli/class_0/0.png", "stimuli/class_0/1.png"]


def _write_events(root, name, stimuli):
    """Write an events file called ``name`` naming ``stimuli``."""
    with open(root / name, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["stim_file", "label", "source_ref"],
            delimiter="\t",
        )
        writer.writeheader()
        for index, relative in enumerate(stimuli):
            writer.writerow(
                {
                    "stim_file": relative,
                    "label": 0,
                    "source_ref": f"item-{index}",
                }
            )


def _combined_set(root, held=STIMULI, named=STIMULI):
    """A set holding ``held`` whose ``events.tsv`` names ``named``."""
    root.mkdir(parents=True)
    (root / "dataset_description.json").write_text('{"Name": "example"}')
    for index, relative in enumerate(held):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (index * 40, 0, 0)).save(root / relative)
    _write_events(root, "events.tsv", named)
    write_manifest(root)
    return root


@pytest.fixture
def combined_set(tmp_path):
    """A complete set whose only events file is ``events.tsv``."""
    return _combined_set(tmp_path / "ds-combined")


def test_an_absent_stimulus_named_in_events_tsv_is_found(tmp_path):
    """A row of ``events.tsv`` with no file behind it is reported."""
    from dnndatasets.events import absent_stimuli

    root = _combined_set(tmp_path / "ds-short", held=STIMULI[:1])

    assert absent_stimuli(root) == [STIMULI[1]]


def test_identical_items_are_found_through_events_tsv(tmp_path):
    """A stimulus two such sets share byte for byte is reported."""
    from dnndatasets.diagnostics.duplicates import identical_items

    first = _combined_set(tmp_path / "ds-first")
    second = _combined_set(tmp_path / "ds-second")

    assert identical_items(first, second) == [
        (relative, relative)
        for relative in sorted(
            STIMULI,
            key=lambda relative: _digest(first / relative),
        )
    ]


def _digest(path):
    """Return the SHA-256 the manifest records for ``path``."""
    from dnndatasets.checksums import sha256_of

    return sha256_of(path)


def test_a_set_holding_both_combined_files_is_refused(tmp_path):
    """``events_all.tsv`` beside ``events.tsv`` is ambiguous and raises,
    as it does in the loader."""
    from dnndatasets.events import absent_stimuli

    root = _combined_set(tmp_path / "ds-both")
    _write_events(root, "events_all.tsv", STIMULI)

    with pytest.raises(ValueError, match="events.tsv"):
        absent_stimuli(root)
