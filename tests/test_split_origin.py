"""Tests that the record names where each split came from.

The downloaders take each requested split from the source split of the
same name; ``split_ratios`` only sets a per-class ceiling for each one.
A request naming ``train`` and ``validation`` with ratios 0.75/0.25
therefore draws both halves from the publisher's own train and
validation splits, and ``SplitOrigin`` records them as coming from the
source whether or not ratios were given.

The record is told which splits the source publishes, from
``DatasetInfo.available_splits``, and which splits the download cut;
a caller that names neither makes no claim.

``subset_info`` depends only on its arguments, so these call it
directly.
"""

import pytest

from dnndatasets.provenance import subset_info
from dnndatasets.vision.imagenet1k import ImageNet1KSubsetConfig

_PUBLISHED = ("train", "validation", "test")


@pytest.fixture
def config():
    """An ImageNet-1K specification with train and validation ratios."""
    return ImageNet1KSubsetConfig(
        category_selection_mode="random",
        random_seed=42,
        num_categories=37,
        files_per_category=72,
        splits=["train", "validation"],
        split_ratios={"train": 0.75, "validation": 0.25},
        streaming=True,
    )


def test_a_published_split_is_recorded_as_coming_from_the_source(config):
    """Ratios allocate a per-class count across the source's splits;
    they do not cut one split into two, so both halves here are the
    publisher's own. Two requests differing only in whether ratios
    were given draw from the same source splits, so the origin is the
    same for both, and passing the source's splits changes no other
    recorded field."""
    record = subset_info(config, source_splits=_PUBLISHED)

    assert record["SplitOrigin"] == {
        "train": "source:train",
        "validation": "source:validation",
    }
    assert record["Splits"] == ["train", "validation"]
    assert record["SplitRatios"] == {"train": 0.75, "validation": 0.25}
    assert record["FilesPerCategory"] == 72
    assert record["RandomSeed"] == 42

    config.split_ratios = None
    without_ratios = subset_info(config, source_splits=_PUBLISHED)

    assert without_ratios["SplitOrigin"] == record["SplitOrigin"]


def test_a_split_the_source_does_not_publish_is_recorded_as_constructed(
    config,
):
    """A request mixing a published split with one cut here. The
    download reports which split it cut, and that split is recorded as
    constructed by ratio."""
    config.splits = ["train", "heldout"]

    record = subset_info(
        config, source_splits=_PUBLISHED, constructed_splits=["heldout"]
    )

    assert record["SplitOrigin"] == {
        "train": "source:train",
        "heldout": "constructed:ratio",
    }


def test_a_constructed_split_without_ratios_says_so(config):
    """Without ratios there is nothing to cut by, so a split the
    source does not publish was not produced by a ratio either."""
    config.splits = ["everything"]
    config.split_ratios = None

    record = subset_info(
        config,
        source_splits=_PUBLISHED,
        constructed_splits=["everything"],
    )

    assert record["SplitOrigin"] == {"everything": "constructed"}


def test_a_caller_that_names_no_source_splits_makes_no_claim(config):
    """Without the source's splits, no origin is recorded. DigiFace and
    the video sources publish no splits, and HMDB51 and UCF101 accept
    ``splits`` and ignore it, so without a reported cut no origin is
    recorded for them either."""
    assert "SplitOrigin" not in subset_info(config)
    assert "SplitOrigin" not in subset_info(config, source_splits=())


def test_a_split_neither_published_nor_cut_gets_no_entry(config):
    """The published split is attributed and the other gets no
    entry."""
    record = subset_info(
        config, source_splits=("train",), constructed_splits=()
    )

    assert record["SplitOrigin"] == {"train": "source:train"}


def test_a_request_naming_no_splits_makes_no_claim(config):
    """Nothing was asked for, so there is nothing to attribute."""
    config.splits = None
    config.split_ratios = None

    record = subset_info(config, source_splits=_PUBLISHED)

    assert "SplitOrigin" not in record
