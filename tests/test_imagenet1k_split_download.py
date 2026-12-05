"""Tests an ImageNet-1K download end to end, offline.

The hub split is replaced by an object offering the two things the
downloader reads from it: iteration over ``{"label", "image"}`` rows,
and ``features["label"].names`` for the class names. Everything else is
real: JPEGs are written to a temporary directory, the events file is
written and read back, and the result is the downloader's own.

These drive ``download()`` itself, so they check the public result and
catch a subset whose contents changed.
"""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

_CLASS_NAMES = ["tench", "goldfish", "great white shark", "stingray"]


@pytest.fixture
def hub(monkeypatch, fake_split):
    """Three images of each of four labels, standing in for the hub.

    ``calls`` is attached so a test can see what each read asked the
    Hub for, which is how the revision a download pins is checked.
    """
    import datasets
    from PIL import Image

    rows = [
        {"label": label, "image": Image.new("RGB", (4, 4), (shade, 0, 0))}
        for label in range(4)
        for shade in (10, 20, 30)
    ]
    calls = []

    def load(*args, **kwargs):
        """Record the load arguments and return the stand-in split."""
        calls.append(kwargs)
        return fake_split(rows, _CLASS_NAMES)

    monkeypatch.setattr(datasets, "load_dataset", load)
    return SimpleNamespace(rows=rows, calls=calls)


def download(tmp_path, revision=None, **fields):
    """Run a download against the fake hub and report the result.

    ``revision`` names the source version, so it is set on the
    download configuration; everything else describes the subset.
    """
    from dnndatasets.api import DownloadConfig
    from dnndatasets.vision.imagenet1k import (
        ImageNet1KDownloader,
        ImageNet1KSubsetConfig,
    )

    subset_config = ImageNet1KSubsetConfig()
    for name, value in fields.items():
        setattr(subset_config, name, value)
    downloader = ImageNet1KDownloader(
        config=DownloadConfig(
            data_dir=str(tmp_path),
            subset_config=subset_config,
            verbose=False,
            revision=revision,
        )
    )
    return downloader.download()


def jpegs(tmp_path):
    """Return the class directory of every JPEG written, sorted."""
    return sorted(path.parent.name for path in tmp_path.rglob("*.jpg"))


def test_a_download_writes_the_images_it_reports(hub, tmp_path):
    """A download writes as many images as its result reports, names
    the categories by the loaded class names of the split, and writes
    one events row per image, each pointing at a file that exists.
    num_stimuli is counted from the events files by the base class, so
    it describes what is on disk, and the directory name carries the
    subset, so two subsets of one dataset do not collide."""
    result = download(tmp_path, categories=[0, 1], files_per_category=2)

    assert result["num_images"] == 4
    assert jpegs(tmp_path) == [
        "class_0000",
        "class_0000",
        "class_0001",
        "class_0001",
    ]
    assert result["categories"] == ["tench", "goldfish"]
    assert result["num_stimuli"] == len(list(tmp_path.rglob("*.jpg")))
    assert "cat-2" in result["dataset_dir"]
    assert "fpc-2" in result["dataset_dir"]

    dataset_dir = tmp_path / result["dataset_dir"].rsplit("/", 1)[-1]
    events = next(tmp_path.rglob("events_train.tsv"))
    header, *rows = events.read_text().strip().splitlines()
    assert len(rows) == result["num_images"]
    assert "synset_id" in header
    column = header.split("\t").index("stim_file")
    for row in rows:
        assert (dataset_dir / row.split("\t")[column]).is_file()


def test_a_limit_larger_than_the_split_takes_what_there_is(hub, tmp_path):
    """A limit beyond the split's size takes every available image."""
    result = download(tmp_path, categories=[0], files_per_category=99)

    assert result["num_images"] == 3, "the split holds three of each label"


def test_a_download_records_the_revision_it_read(hub, tmp_path):
    """A Hub dataset is a git repository, so its name is a place and
    not a version. Without this a set says what it asked for and
    nothing about what answered. ImageNet-1K reads the Hub several
    times for one download, and a repository that moved between two of
    them would hand back splits from different commits, so the revision
    is resolved once and passed to each read."""
    result = download(
        tmp_path,
        categories=[0, 1],
        files_per_category=1,
        splits=["train", "validation"],
    )

    description = json.loads(
        (Path(result["dataset_dir"]) / "dataset_description.json").read_text()
    )
    recorded = description["SourceVersion"]

    assert recorded["RepoId"] == "ILSVRC/imagenet-1k"
    assert re.fullmatch(r"[0-9a-f]{40}", recorded["Revision"])
    asked = [call.get("revision") for call in hub.calls]
    assert asked, "the hub was not read at all"
    assert set(asked) == {recorded["Revision"]}


def test_a_download_reads_the_revision_it_was_given(hub, tmp_path):
    """A set is rebuilt by handing its own recorded revision back."""
    named = "0123456789abcdef0123456789abcdef01234567"

    result = download(
        tmp_path,
        categories=[0],
        files_per_category=1,
        revision=named,
    )

    description = json.loads(
        (Path(result["dataset_dir"]) / "dataset_description.json").read_text()
    )

    assert description["SourceVersion"]["Revision"] == named
    assert {call.get("revision") for call in hub.calls} == {named}


def _refs(tmp_path):
    """The source references an events file says were taken."""
    refs = set()
    for events in sorted(tmp_path.rglob("events_*.tsv")):
        header, *rows = events.read_text().strip().splitlines()
        columns = header.split("\t")
        refs |= {
            dict(zip(columns, row.split("\t")))["source_ref"] for row in rows
        }
    return refs


def test_two_sibling_sets_share_no_items(hub, tmp_path):
    """What the exclusion is for: a second set drawn from the same
    source that provably holds none of the first set's items.

    The stand-in holds three images of label 1, so asking for two and
    then two more without exclusion would have to overlap.
    """
    first = tmp_path / "first"
    built = download(
        first,
        categories=[1],
        files_per_category=2,
        splits=["train"],
        streaming=False,
        random_seed=42,
    )
    held = _refs(first)

    second = tmp_path / "second"
    download(
        second,
        categories=[1],
        files_per_category=1,
        splits=["train"],
        streaming=False,
        random_seed=42,
        exclude_items_from=built["dataset_dir"],
    )

    assert held
    assert _refs(second)
    assert held & _refs(second) == set()


def test_an_exclusion_is_honoured_when_streaming(hub, tmp_path):
    """A streamed download leaves out the excluded positions.

    honours_item_exclusion is declared on the class, so it holds for
    every retrieval mode. A seeded *draw* needs the labels up front,
    which streaming does not have; leaving out positions that are
    already named needs no lookahead, since the loop enumerates them.
    """
    download(
        tmp_path,
        categories=[1],
        files_per_category=2,
        splits=["train"],
        streaming=True,
        exclude_items=["train:3", "train:4"],
    )

    events = next(tmp_path.rglob("events_train.tsv"))
    header, *rows = events.read_text().strip().splitlines()
    columns = header.split("\t")
    refs = {dict(zip(columns, row.split("\t")))["source_ref"] for row in rows}

    assert "train:3" not in refs
    assert "train:4" not in refs
    assert refs == {"train:5"}


def test_an_exclusion_is_honoured_in_bulk(hub, tmp_path):
    """The materialised path drops the positions before the draw, so
    a request for what remains still yields it. ``source_ref`` names
    the split and the position, here label 1's last position, 5, of
    the stand-in split's three images per label in label order."""
    download(
        tmp_path,
        categories=[1],
        files_per_category=1,
        splits=["train"],
        streaming=False,
        random_seed=42,
        exclude_items=["train:3", "train:4"],
    )

    events = next(tmp_path.rglob("events_train.tsv"))
    header, *rows = events.read_text().strip().splitlines()
    columns = header.split("\t")
    refs = {dict(zip(columns, row.split("\t")))["source_ref"] for row in rows}

    assert refs == {"train:5"}
