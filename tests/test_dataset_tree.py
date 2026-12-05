"""Tests for rendering a constructed dataset's layout.

The layout is the same for every dataset the package writes, and the
rendering shows it, including any part of it that is missing.

Large directories are summarised by count, so the handful of files that
carry the structure stay visible.
"""

import pytest

from dnndatasets.bids import dataset_tree


@pytest.fixture
def constructed(tmp_path):
    """A set with the shape every constructed dataset has."""
    root = tmp_path / "ds-example_split-t_cat-2_fpc-3"
    for split, classes in (("train", ("class_0000", "class_0001")),):
        for name in classes:
            directory = root / "stimuli" / split / name
            directory.mkdir(parents=True)
            for index in range(3):
                (directory / f"{index:07d}.jpg").write_text("x")
    citation = root / "sourcedata" / "citation"
    citation.mkdir(parents=True)
    for name in ("boilerplate.txt", "boilerplate.tex", "citation.bib"):
        (citation / name).write_text("x")
    (root / "dataset_description.json").write_text("{}")
    (root / "events_train.tsv").write_text("stim_file\n")
    (root / "events_train.json").write_text("{}")
    (root / "README").write_text("x")
    (root / "checksums.tsv").write_text("path\tbytes\tsha256\n")
    return root


def test_every_file_that_carries_the_structure_is_shown(constructed):
    """The first line of the rendering names the dataset root. README,
    description, events files and top directories appear, directories
    with a trailing slash, and hidden files are not rendered."""
    (constructed / ".gitattributes").write_text("x")

    rendered = dataset_tree(constructed)

    assert rendered.splitlines()[0] == "ds-example_split-t_cat-2_fpc-3/"
    for name in (
        "README",
        "dataset_description.json",
        "events_train.tsv",
        "events_train.json",
        "stimuli/",
        "sourcedata/",
        "citation/",
    ):
        assert name in rendered, name
    assert ".gitattributes" not in rendered


def test_a_large_directory_is_summarised(tmp_path):
    """A directory beyond the entry limit is summarised by count."""
    root = tmp_path / "ds-big"
    crowded = root / "stimuli" / "train" / "class_0000"
    crowded.mkdir(parents=True)
    for index in range(40):
        (crowded / f"{index:07d}.jpg").write_text("x")

    rendered = dataset_tree(root, max_entries=5)

    assert "more" in rendered
    assert rendered.count(".jpg") <= 5


def test_the_depth_can_be_bounded(constructed):
    """A depth bound leaves out the entries below it, and a branch cut
    at the bound reports its size."""
    shallow = dataset_tree(constructed, max_depth=1)

    assert "stimuli/" in shallow
    assert "class_0000" not in shallow
    assert "entries" in dataset_tree(constructed, max_depth=2)
