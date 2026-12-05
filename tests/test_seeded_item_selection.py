"""Which items of a class a download takes, and under which seed.

The behaviour differs by mode, because the cost does. A materialised
split is an Arrow table whose label column reads locally, so the
membership of each class is known and an exact seeded draw needs no
further transfer. A stream does not know a class's membership until it
has read the whole split, which for ImageNet-1K's 1.28 M-row train
split takes tens of minutes before the first image is written.

So a materialised download draws its items under the seed, a streamed
one takes them in the source's order, and the record says which, since
the two are not the same set and one cannot be rebuilt from the other.

Each class is drawn under its own generator, so which items a class
contributes does not change when a different set of classes is asked
for. A draw is sorted before use, as in ``ecoset._cap`` and
``video.archive.select_clips``, so what is written follows the source's
order however the draw came out.

``identifier`` is the item's position in the source split, counted from
zero, in both modes; item-level exclusion refers to this field.
"""

import json
from pathlib import Path

import pytest

from dnndatasets.selection import seeded_positions, source_positions

_CLASS_NAMES = ["tench", "goldfish", "great white shark", "stingray"]


@pytest.fixture
def labels():
    """Twelve items of each of four classes, interleaved."""
    return [index % 4 for index in range(48)]


# --------------------------------------------------------------------
# The draw itself
# --------------------------------------------------------------------


def test_positions_are_recorded_in_the_sources_order(labels):
    """Each selected class's positions are listed in the source's
    order, and only the selected classes have positions recorded."""
    positions = source_positions(labels, selected=[0, 1])

    assert sorted(positions) == [0, 1]
    assert positions[0] == list(range(0, 48, 4))
    assert positions[1] == list(range(1, 48, 4))


def test_a_selected_class_the_source_never_yields_is_absent(labels):
    """It has no entry, so it does not read as a class that was found
    and held nothing."""
    positions = source_positions(labels, selected=[0, 99])

    assert sorted(positions) == [0]


def test_one_seed_draws_the_same_items_twice(labels):
    """One seed draws the same items on every call and another seed
    draws different ones. The draw is not the first items the source
    yields, each drawn position belongs to the class it was drawn for,
    and each class's drawn positions are sorted in the source's
    order."""
    positions = source_positions(labels, selected=[0, 1, 2, 3])

    drawn = seeded_positions(positions, quota=3, seed=42)

    assert drawn == seeded_positions(positions, quota=3, seed=42)
    assert drawn != seeded_positions(positions, quota=3, seed=43)
    assert drawn != {label: places[:3] for label, places in positions.items()}
    for label, places in drawn.items():
        assert places == sorted(places)
        assert set(places) <= set(positions[label])


def test_a_quota_of_zero_takes_nothing(labels):
    """A quota of zero draws no item from any class."""
    positions = source_positions(labels, selected=[0, 1])

    assert seeded_positions(positions, quota=0, seed=42) == {0: [], 1: []}


def test_a_class_draw_does_not_depend_on_the_other_classes_asked_for(
    labels,
):
    """Adding a class to a request must not change which items the
    classes already in it contribute, or two sets sharing a class
    cannot be compared on it."""
    alone = seeded_positions(
        source_positions(labels, selected=[2]), quota=3, seed=42
    )
    alongside = seeded_positions(
        source_positions(labels, selected=[0, 1, 2, 3]), quota=3, seed=42
    )

    assert alone[2] == alongside[2]


def test_the_quota_may_differ_between_classes(labels):
    """``sample_fraction`` gives each class a share of what it holds,
    so the quota is per class."""
    positions = source_positions(labels, selected=[0, 1])

    drawn = seeded_positions(positions, quota={0: 2, 1: 5}, seed=42)

    assert [len(drawn[0]), len(drawn[1])] == [2, 5]


# --------------------------------------------------------------------
# What a download does with it
# --------------------------------------------------------------------


@pytest.fixture
def hub(monkeypatch, labels, fake_split):
    """Twelve images of each of four labels, standing in for the hub."""
    import datasets
    from PIL import Image

    rows = [
        {"label": label, "image": Image.new("RGB", (4, 4), (index, 0, 0))}
        for index, label in enumerate(labels)
    ]
    monkeypatch.setattr(
        datasets,
        "load_dataset",
        lambda *args, **kwargs: fake_split(
            rows, _CLASS_NAMES, not kwargs.get("streaming", False)
        ),
    )
    return rows


def download(tmp_path, **fields):
    """Run a download against the fake hub and report the result."""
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
            data_dir=str(tmp_path), subset_config=subset_config, verbose=False
        )
    )
    return downloader.download()


def identifiers(tmp_path, label=None):
    """The source positions an events file says were taken."""
    events = next(tmp_path.rglob("events_*.tsv"))
    header, *rows = events.read_text().strip().splitlines()
    columns = header.split("\t")
    found = [
        int(values["identifier"])
        for values in (dict(zip(columns, row.split("\t"))) for row in rows)
        if label is None or int(values["label"]) == label
    ]
    return sorted(found)


def recorded(result, field):
    """Return one field of the SubsetInfo a download recorded."""
    description = json.loads(
        (Path(result["dataset_dir"]) / "dataset_description.json").read_text()
    )
    return description["SubsetInfo"][field]


def test_a_materialised_download_draws_its_items_under_the_seed(hub, tmp_path):
    """For a materialised download, the seed alone settles the set: one
    seed takes the same items twice, another seed other items, and
    twelve items of a class with three asked for are not positions 0,
    4 and 8. Each identifier is where the item sits in the split the
    source published, counted from zero, which is what item-level
    exclusion refers to, and the record says the items were drawn
    under the seed."""
    request = dict(categories=[0, 1], files_per_category=3, streaming=False)

    result = download(tmp_path / "first", random_seed=42, **request)
    download(tmp_path / "second", random_seed=42, **request)
    download(tmp_path / "other", random_seed=43, **request)

    first = identifiers(tmp_path / "first")
    assert first == identifiers(tmp_path / "second")
    assert first != identifiers(tmp_path / "other")
    assert identifiers(tmp_path / "first", label=0) != [0, 4, 8]
    assert set(identifiers(tmp_path / "first", label=1)) <= set(
        range(1, 48, 4)
    )
    assert recorded(result, "ItemSelection") == "seeded"


def test_a_streamed_download_takes_them_in_the_sources_order(hub, tmp_path):
    """A stream cannot know a class's membership without reading the
    whole split, so it takes the items in the source's order whatever
    the seed, and the record says so, since a streamed set cannot be
    rebuilt by a seeded draw."""
    request = dict(categories=[0], files_per_category=3, streaming=True)

    result = download(tmp_path / "a", random_seed=42, **request)
    download(tmp_path / "b", random_seed=43, **request)

    assert identifiers(tmp_path / "a", label=0) == [0, 4, 8]
    assert identifiers(tmp_path / "b") == identifiers(tmp_path / "a")
    assert recorded(result, "ItemSelection") == "source-order"
