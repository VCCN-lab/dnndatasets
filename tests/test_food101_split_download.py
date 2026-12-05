"""Tests a Food-101 download end to end, offline.

``Food101SubsetConfig.streaming`` defaults to ``False``, so the bulk
path is what a caller who does not ask for streaming gets. Both the
bulk and the streaming path divide ``files_per_category`` between the
requested splits by ``split_ratios``, so the two produce sets of the
same size.

The hub split is replaced by an object offering what the downloader
reads of it: iteration over ``{"label", "image"}`` rows and
``features["label"].names``. Everything else is real, and the
assertions are on the JPEGs that reach the disk.
"""

import json
from pathlib import Path

import pytest

_NAMES = ["apple_pie", "baby_back_ribs"] + [
    f"category_{index:03d}" for index in range(2, 101)
]


@pytest.fixture
def hub(monkeypatch, fake_split):
    """Six images of each of two labels, standing in for the hub.

    Labels 0 and 1 are named as Food-101 names them, because a bulk
    configuration reads the names off the split while a streaming one
    uses the vendored list, and the two paths have to agree on the
    directory a category is written to.
    """
    import datasets
    from PIL import Image

    rows = [
        {"label": label, "image": Image.new("RGB", (4, 4), (shade, 0, 0))}
        for label in range(2)
        for shade in range(10, 70, 10)
    ]
    monkeypatch.setattr(
        datasets,
        "load_dataset",
        lambda *args, **kwargs: fake_split(
            rows, _NAMES, not kwargs.get("streaming", False)
        ),
    )
    return rows


def download(tmp_path, **fields):
    """Run a download against the fake hub and report the result."""
    from dnndatasets.api import DownloadConfig
    from dnndatasets.vision.food101 import (
        Food101Downloader,
        Food101SubsetConfig,
    )

    subset_config = Food101SubsetConfig()
    for name, value in fields.items():
        setattr(subset_config, name, value)
    downloader = Food101Downloader(
        config=DownloadConfig(
            data_dir=str(tmp_path), subset_config=subset_config, verbose=False
        )
    )
    return downloader.download()


def per_split_counts(tmp_path):
    """How many JPEGs each split holds for each category directory."""
    counts = {}
    for path in tmp_path.rglob("*.jpg"):
        key = (path.parent.parent.name, path.parent.name)
        counts[key] = counts.get(key, 0) + 1
    return counts


def test_the_bulk_path_agrees_with_the_streaming_path(hub, tmp_path):
    """The same request, read two ways, is the same set.

    Only the acquisition handle differs between the two, so a caller
    who turns streaming on may not get a differently sized set. The
    bulk path divides the per-class budget between the splits: 4 items
    per class at 0.75/0.25 is 3 and 1, so 8 images in all.
    """
    request = dict(
        categories=[0, 1],
        files_per_category=4,
        splits=["train", "test"],
        split_ratios={"train": 0.75, "test": 0.25},
    )

    bulk = download(tmp_path / "bulk", **request)
    streamed = download(tmp_path / "streamed", streaming=True, **request)

    assert bulk["num_images"] == streamed["num_images"] == 8
    assert sorted(per_split_counts(tmp_path / "bulk").values()) == [1, 1, 3, 3]
    assert per_split_counts(tmp_path / "bulk") == per_split_counts(
        tmp_path / "streamed"
    )


def test_a_budget_without_ratios_still_fills_each_split(hub, tmp_path):
    """Without ratios there is nothing to distribute, and each split
    takes the whole per-category count."""
    result = download(
        tmp_path,
        categories=[0, 1],
        files_per_category=3,
        splits=["train", "test"],
    )

    assert result["num_images"] == 12
    assert set(per_split_counts(tmp_path).values()) == {3}


def identifiers(tmp_path, label=None):
    """The source positions an events file says were taken."""
    found = []
    for events in sorted(tmp_path.rglob("events_*.tsv")):
        header, *rows = events.read_text().strip().splitlines()
        columns = header.split("\t")
        found.extend(
            int(values["identifier"])
            for values in (dict(zip(columns, row.split("\t"))) for row in rows)
            if label is None or int(values["label"]) == label
        )
    return sorted(found)


def recorded(result, field):
    """Return one field of the SubsetInfo a download recorded."""
    description = json.loads(
        (Path(result["dataset_dir"]) / "dataset_description.json").read_text()
    )
    return description["SubsetInfo"].get(field)


def sidecar(tmp_path):
    """What the events sidecar says each column holds."""
    return json.loads(next(tmp_path.rglob("events_*.json")).read_text())


def test_the_identifier_is_the_position_in_the_source_split(hub, tmp_path):
    """The six images of label 1 sit at positions 6 to 11, so those are
    the numbers an events row may carry.

    An identifier is a position in the split the source published, the
    reading under which item-level exclusion can refer to it. It does
    not depend on which classes were selected, so two sets sharing a
    class agree about which item is which, and it is the same whichever
    way the split was read.
    """
    request = dict(files_per_category=6, splits=["train"])

    download(tmp_path / "one", categories=[1], **request)
    download(tmp_path / "both", categories=[0, 1], **request)
    download(tmp_path / "streamed", categories=[1], streaming=True, **request)

    expected = [6, 7, 8, 9, 10, 11]
    assert identifiers(tmp_path / "one", label=1) == expected
    assert identifiers(tmp_path / "both", label=1) == expected
    assert identifiers(tmp_path / "streamed") == expected


def test_the_sidecar_says_what_the_identifier_column_holds(hub, tmp_path):
    """Food-101's sidecar describes the identifier as a position in
    the source split, not as the shared default's identity/subject
    identifier, which is DigiFace's meaning."""
    download(
        tmp_path,
        categories=[1],
        files_per_category=2,
        splits=["train"],
    )

    description = sidecar(tmp_path)["identifier"]["Description"].lower()

    assert "identity" not in description
    assert "position" in description or "index" in description


def test_a_materialised_download_draws_its_items_under_the_seed(hub, tmp_path):
    """Six images of the class, two asked for: the seed decides which
    two, one seed takes the same two again, and the description
    records that the items were drawn under the seed. Bulk is
    Food-101's default mode, so this is what a caller gets without
    asking for anything."""
    request = dict(categories=[1], files_per_category=2, splits=["train"])

    result = download(tmp_path / "a", random_seed=42, **request)
    download(tmp_path / "again", random_seed=42, **request)
    download(tmp_path / "b", random_seed=43, **request)

    assert identifiers(tmp_path / "a") != identifiers(tmp_path / "b")
    assert identifiers(tmp_path / "a") == identifiers(tmp_path / "again")
    assert recorded(result, "ItemSelection") == "seeded"


def test_a_streamed_download_takes_the_sources_order(hub, tmp_path):
    """A stream cannot know a class's membership without reading the
    whole split, so it takes what comes first and the record says so."""
    result = download(
        tmp_path,
        categories=[1],
        files_per_category=2,
        splits=["train"],
        random_seed=42,
        streaming=True,
    )

    assert identifiers(tmp_path) == [6, 7]
    assert recorded(result, "ItemSelection") == "source-order"


def test_an_events_row_says_where_its_item_sits_in_the_source(hub, tmp_path):
    """The stand-in split holds six images of each label in label
    order, so label 1 sits at positions 6 to 11."""
    download(
        tmp_path,
        categories=[1],
        files_per_category=2,
        splits=["train"],
        random_seed=42,
    )

    events = next(tmp_path.rglob("events_train.tsv"))
    header, *rows = events.read_text().strip().splitlines()
    columns = header.split("\t")
    refs = {dict(zip(columns, row.split("\t")))["source_ref"] for row in rows}

    assert refs <= {f"train:{index}" for index in range(6, 12)}
    assert len(refs) == 2
