"""Tests for comparing the manifests of two stimulus sets.

``compare_manifests`` takes two manifests as ``read_manifest`` returns
them, or two set directories whose manifests it reads, and returns the
sorted paths whose SHA-256 differs between the two or that only one of
them lists.
"""

import pytest

from dnndatasets.checksums import ManifestEntry, write_manifest


def _entry(digest):
    """Return a manifest entry for a file whose SHA-256 is ``digest``."""
    return ManifestEntry(size=3, sha256=digest)


@pytest.fixture
def two_sets(tmp_path):
    """Two sets on ``tmp_path``, each with its manifest written.

    They share ``same.txt``, differ in the contents of
    ``stimuli/changed.png``, and each holds one file the other lacks.
    """
    contents = {
        "first": {
            "same.txt": b"same",
            "stimuli/changed.png": b"before",
            "stimuli/only-first.png": b"first",
        },
        "second": {
            "same.txt": b"same",
            "stimuli/changed.png": b"after",
            "events_only-second.tsv": b"second",
        },
    }
    roots = []
    for name, files in contents.items():
        root = tmp_path / f"ds-{name}"
        for relative, data in files.items():
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            (root / relative).write_bytes(data)
        write_manifest(root)
        roots.append(root)
    return roots


def test_differing_and_one_sided_paths_are_returned_sorted():
    """A changed digest and a path on one side only are returned, sorted,
    whichever manifest is given first."""
    from dnndatasets.checksums import compare_manifests

    first = {
        "z.png": _entry("1"),
        "same.png": _entry("2"),
        "changed.png": _entry("3"),
    }
    second = {
        "same.png": _entry("2"),
        "changed.png": _entry("4"),
        "a.png": _entry("5"),
    }

    expected = ["a.png", "changed.png", "z.png"]
    assert compare_manifests(first, second) == expected
    assert compare_manifests(second, first) == expected


def test_two_set_directories_are_compared_by_their_manifests(two_sets):
    """Given two set directories, their manifests are read and compared."""
    from dnndatasets.checksums import compare_manifests

    first, second = two_sets

    assert compare_manifests(first, second) == [
        "events_only-second.tsv",
        "stimuli/changed.png",
        "stimuli/only-first.png",
    ]
    assert compare_manifests(str(first), str(first)) == []
