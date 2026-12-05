"""Tests for cutting a source's items into splits by ratio and seed.

A source that publishes no splits of its own yields one pool of
items. ``partition_items`` assigns each of them to one requested
split, in the proportions ``split_ratios`` names, so a request for
train and validation gets two disjoint sets covering the pool.

Every item is assigned, the remainder included, which is the
difference between cutting a pool and capping one. The ceilings are
``dnndatasets.quotas``.
"""

import pytest

from dnndatasets.partition import partition_items

_RATIOS = {"train": 0.8, "validation": 0.2}


def test_one_split_takes_everything():
    """Nothing to divide: a pool asked for under one name is that
    split, whatever the ratios say."""
    assigned = partition_items(range(10), ["train"], _RATIOS, seed=17)

    assert list(assigned) == ["train"]
    assert assigned["train"] == list(range(10))


def test_the_proportions_follow_the_ratios():
    """The split sizes follow the requested ratios, and the cut is not
    a slice in arrival order, so a pool ordered by class, identity or
    capture date is not split along that order."""
    assigned = partition_items(
        range(100), ["train", "validation"], _RATIOS, seed=17
    )

    assert len(assigned["train"]) == 80
    assert len(assigned["validation"]) == 20
    assert assigned["validation"] != list(range(80, 100))


def test_every_item_is_assigned_exactly_once():
    """A partition, not a pair of capped selections: the splits cover
    the pool and do not overlap. 37 items at 0.8 is 29.6; whatever the
    boundary rounds to, the counts sum to 37."""
    assigned = partition_items(
        range(37), ["train", "validation"], _RATIOS, seed=17
    )

    train, validation = set(assigned["train"]), set(assigned["validation"])
    assert train | validation == set(range(37))
    assert not train & validation
    assert sum(len(items) for items in assigned.values()) == 37


def test_one_seed_gives_one_partition():
    """So a set rebuilds to the same splits, which is the claim, and
    another seed gives another partition: the seed is doing the
    cutting, not the order the items arrived in."""
    first = partition_items(
        range(50), ["train", "validation"], _RATIOS, seed=17
    )
    second = partition_items(
        range(50), ["train", "validation"], _RATIOS, seed=17
    )
    other = partition_items(
        range(50), ["train", "validation"], _RATIOS, seed=18
    )

    assert first == second
    assert first != other


def test_a_stratum_partitions_independently():
    """Each class is cut separately, so adding a class does not
    reshuffle the others: the stratum enters the seed, so each class
    has its own generator."""
    alone = partition_items(
        range(20),
        ["train", "validation"],
        _RATIOS,
        seed=17,
        stratum="n02084071",
    )
    beside = partition_items(
        range(20),
        ["train", "validation"],
        _RATIOS,
        seed=17,
        stratum="n02084071",
    )
    other = partition_items(
        range(20),
        ["train", "validation"],
        _RATIOS,
        seed=17,
        stratum="n02121808",
    )

    assert alone == beside
    assert alone != other


def test_several_splits_without_ratios_are_refused():
    """Several splits need ratios to say which items go where."""
    with pytest.raises(ValueError, match="split_ratios"):
        partition_items(range(10), ["train", "validation"], None, seed=17)


def test_ratios_asking_for_more_than_the_pool_are_refused():
    """Two shares that sum past the whole state two different pools."""
    with pytest.raises(ValueError, match="sums to"):
        partition_items(
            range(10),
            ["train", "validation"],
            {"train": 0.8, "validation": 0.4},
            seed=17,
        )


def test_an_unnamed_split_takes_what_the_named_ones_leave():
    """The same rule quotas uses, so the two do not disagree about
    what an omitted ratio means."""
    assigned = partition_items(
        range(100),
        ["train", "validation", "test"],
        {"train": 0.6},
        seed=17,
    )

    assert len(assigned["train"]) == 60
    assert len(assigned["validation"]) == 20
    assert len(assigned["test"]) == 20


def test_a_small_share_still_takes_the_remainder():
    """Shares are read as cumulative boundaries, not truncated one by
    one, so a tenth of four items is the one item left over."""
    assigned = partition_items(
        range(4),
        ["train", "validation"],
        {"train": 0.9, "validation": 0.1},
        seed=17,
    )

    assert len(assigned["train"]) == 3
    assert len(assigned["validation"]) == 1


def test_an_empty_pool_gives_empty_splits():
    """A category the source held nothing for is not an error here:
    the retrieval said so already."""
    assigned = partition_items([], ["train", "validation"], _RATIOS, seed=17)

    assert assigned == {"train": [], "validation": []}


def test_the_splits_come_back_in_the_order_requested():
    """So a record written from them reads in the order asked for."""
    assigned = partition_items(
        range(10), ["validation", "train"], _RATIOS, seed=17
    )

    assert list(assigned) == ["validation", "train"]


def test_no_seed_still_partitions():
    """A request without a seed still partitions every item."""
    assigned = partition_items(
        range(10), ["train", "validation"], _RATIOS, seed=None
    )

    assert sum(len(items) for items in assigned.values()) == 10
