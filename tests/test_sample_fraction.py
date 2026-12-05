"""Tests for ``sample_fraction``, a per-class share of a dataset.

The field is declared on :class:`SubsetConfig`, written into the
directory name as ``{N}pct``, recorded in the provenance as
``SampleFraction`` and parsed back out of a directory name by
``naming.py``.

A fraction needs the size of the population it is a fraction of. Two
sites know that, because they hold the class's entries as a list before
choosing: ecoset's per-category cap and the video archive's per-class
clip selection. Everywhere else the quota is a counter incremented
while reading, and on a streamed source the total is not known until
the stream has ended, so "a tenth of each class" cannot be honoured
there without reading all of it.

A dataset that cannot honour a fraction refuses it. The refusal is
keyed on whether the dataset can honour the request: a bulk Food-101
download counts as it reads too. A retrieval mode a source does not
support is refused the same way.
"""

from types import SimpleNamespace

import pytest

from dnndatasets.base import DownloadConfig, per_category_quota


def _entries(count):
    """Archive entries as ecoset's selection sees them.

    ``_cap`` orders a category by ``entry.name``, so a stand-in needs
    that attribute and nothing else.
    """
    return [
        SimpleNamespace(name=f"item-{index:03d}") for index in range(count)
    ]


def test_no_quota_keeps_the_whole_population():
    """Without a count or a fraction, the whole class is kept."""
    assert per_category_quota(40, None, None) == 40


@pytest.mark.parametrize(
    "available,count,expected",
    [(40, 40, 40)],
)
def test_a_count_within_the_class_is_taken(available, count, expected):
    """A count no larger than the class holds is taken as given."""
    assert per_category_quota(available, count, None) == expected


@pytest.mark.parametrize(
    "available,fraction,expected",
    [(10, 1.0, 10), (7, 0.5, 4)],
)
def test_a_fraction_is_taken_of_the_population(available, fraction, expected):
    """Rounded, so 0.5 of seven is four."""
    assert per_category_quota(available, None, fraction) == expected


def test_a_fraction_keeps_a_small_class_present():
    """A tenth of two items is one, not none.

    Every class ``SubsetInfo`` records as selected keeps at least one
    item.
    """
    assert per_category_quota(2, None, 0.1) == 1


def test_asking_for_both_a_count_and_a_fraction_is_refused():
    """Two quotas for one class is a specification error, not a guess."""
    with pytest.raises(ValueError, match="sample_fraction"):
        per_category_quota(40, 10, 0.5)


@pytest.mark.parametrize("fraction", [0.0, 1.5])
def test_a_fraction_outside_the_unit_interval_is_refused(fraction):
    """A fraction outside (0, 1] raises ValueError."""
    with pytest.raises(ValueError, match="sample_fraction"):
        per_category_quota(40, None, fraction)


def test_a_dataset_that_cannot_honour_a_fraction_refuses_it():
    """Food-101 counts while it reads, so a fraction raises."""
    from dnndatasets.vision.food101 import (
        Food101Downloader,
        Food101SubsetConfig,
    )

    with pytest.raises(ValueError, match="sample_fraction"):
        Food101Downloader(
            config=DownloadConfig(
                subset_config=Food101SubsetConfig(sample_fraction=0.1)
            )
        )


@pytest.mark.parametrize("name", ["audioset"])
def test_a_dataset_that_knows_a_class_size_accepts_a_fraction(name):
    """A dataset reading its index whole knows each class's size before
    choosing, so its downloader accepts a share."""
    from dnndatasets.base import SubsetConfig
    from dnndatasets.builtin import register_builtin_datasets
    from dnndatasets.registry import create_dataset_downloader

    register_builtin_datasets()
    config = DownloadConfig(subset_config=SubsetConfig(sample_fraction=0.1))

    downloader = create_dataset_downloader(name, config=config)

    assert downloader.config.subset_config.sample_fraction == 0.1


def test_ecoset_takes_a_fraction_of_each_category():
    """Ecoset's cap holds each category as a list and takes a share,
    selecting the same entries under one seed."""
    from dnndatasets.vision.ecoset import _cap

    group = _entries(10)

    kept = _cap(group, None, 0.4, random_seed=42)
    again = _cap(group, None, 0.4, random_seed=42)

    assert len(kept) == 4
    assert {entry.name for entry in kept} <= {entry.name for entry in group}
    assert [entry.name for entry in kept] == [entry.name for entry in again]


def test_the_video_selection_takes_a_fraction_of_each_class():
    """The video clip selection takes the fraction from each class."""
    from dnndatasets.video.archive import select_clips

    names = [f"class_a/clip{index}.avi" for index in range(10)]
    names += [f"class_b/clip{index}.avi" for index in range(10)]

    kept = select_clips(
        names,
        prefix=None,
        classes=None,
        num_classes=None,
        clips_per_class=None,
        sample_fraction=0.3,
        random_seed=42,
    )

    assert len(kept) == 6, "three of ten in each of two classes"
