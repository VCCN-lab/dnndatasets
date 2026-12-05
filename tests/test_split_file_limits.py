"""Tests how a per-category budget is divided between the splits.

``files_per_category`` is the number of items per class a request asks
for, and ``split_ratios`` says how that number is shared out between
the requested splits. The arithmetic decides how large a published
stimulus set is, which is the number an experiment reports, and the
downloaders and the citation boilerplate share one computation of it.

A budget is a ceiling: the shares never sum to more than it holds, a
split the ratios do not name takes what the named ones leave, and each
share is truncated to whole items. These drive the shared computation
directly.
"""

import warnings

import pytest

from dnndatasets.quotas import split_file_limits, split_shares
from dnndatasets.vision.food101 import Food101SubsetConfig
from dnndatasets.vision.imagenet1k import ImageNet1KSubsetConfig

_SPLITS = ["train", "validation"]


def test_nothing_to_divide_yields_no_shares():
    """With no budget there is no ceiling to impose, a request naming
    no splits yields no shares, and ``download()`` may be called
    without a subset config at all."""
    assert split_shares(None, _SPLITS, {"train": 0.75}) == {}
    assert split_shares(100, [], {"train": 0.9}) == {}
    assert split_file_limits(None, ["train"]) == {}


def test_a_budget_without_ratios_applies_whole_to_each_split():
    """Without ratios each split takes the whole per-category budget."""
    assert split_shares(10, _SPLITS, None) == {
        "train": 10,
        "validation": 10,
    }


@pytest.mark.parametrize(
    "budget, ratios, shares",
    [
        pytest.param(
            10,
            {"train": 0.75, "validation": 0.25},
            {"train": 7, "validation": 2},
            id="truncated",
        ),
    ],
)
def test_ratios_divide_the_budget_between_the_splits(budget, ratios, shares):
    """Ratios divide the per-category budget between the splits, and a
    fractional share is truncated to whole items: 10 items per class at
    0.75/0.25 is 7 and 2."""
    assert split_shares(budget, _SPLITS, ratios) == shares


def test_an_unnamed_split_takes_what_the_named_ones_leave():
    """A split the ratios do not name takes what the named ones leave.

    A ratio of 0.9 for train leaves a tenth of the budget, so
    validation takes ten items and the two together take the hundred
    that were asked for.
    """
    assert split_shares(100, _SPLITS, {"train": 0.9}) == {
        "train": 90,
        "validation": 10,
    }


def test_several_unnamed_splits_divide_the_leftover_evenly():
    """Splits the ratios do not name share the leftover evenly."""
    splits = ["train", "validation", "test"]

    assert split_shares(100, splits, {"train": 0.5}) == {
        "train": 50,
        "validation": 25,
        "test": 25,
    }


def test_the_budget_is_never_exceeded():
    """Whatever the ratios, the shares sum to the budget at most.

    Where ratios are given: without them each split takes the whole
    per-category count on its own, which is what
    test_a_budget_without_ratios_applies_whole_to_each_split pins.
    """
    cases = [
        {"train": 0.9},
        {"train": 0.5},
        {"train": 0.75, "validation": 0.25},
        {"validation": 0.1},
    ]
    for ratios in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            shares = split_shares(100, _SPLITS, ratios)
        assert sum(shares.values()) <= 100, ratios


def test_ratios_asking_for_more_than_the_budget_are_refused():
    """90 and 50 items per class cannot both come out of a budget of
    100, so the request states two things that cannot both hold."""
    with pytest.raises(ValueError, match="more items per category"):
        split_shares(100, _SPLITS, {"train": 0.9, "validation": 0.5})


def test_ratios_that_sum_to_one_in_thirds_are_not_refused():
    """Three thirds sum to 0.9999999999999999, which is not an
    overshoot and must not be read as one."""
    splits = ["train", "validation", "test"]
    third = 1.0 / 3.0

    shares = split_shares(
        99, splits, {"train": third, "validation": third, "test": third}
    )

    assert sum(shares.values()) <= 99


def test_a_single_split_named_as_a_string_is_accepted():
    """``splits`` reaches the downloaders as a string or a list."""
    assert split_shares(10, "train", None) == {"train": 10}


def test_the_limits_come_off_the_configuration():
    """The per-split limits are read from a subset configuration."""
    config = ImageNet1KSubsetConfig(
        files_per_category=72,
        splits=["train", "validation"],
        split_ratios={"train": 0.75, "validation": 0.25},
    )

    assert split_file_limits(config) == {"train": 54, "validation": 18}


def test_the_configuration_may_be_overridden_with_the_splits_in_hand():
    """The downloaders resolve the requested splits before reading
    them, and pass the resolved list on."""
    config = ImageNet1KSubsetConfig(
        files_per_category=100,
        splits="train",
        split_ratios={"train": 0.9},
    )

    assert split_file_limits(config, ["train", "validation"]) == {
        "train": 90,
        "validation": 10,
    }


def test_the_two_vision_downloaders_divide_a_budget_identically():
    """ImageNet-1K and Food-101 take the same fields and so must
    reach the same per-split ceiling from them."""
    fields = dict(
        files_per_category=100,
        splits=["train", "test"],
        split_ratios={"train": 0.9},
    )

    imagenet = split_file_limits(ImageNet1KSubsetConfig(**fields))
    food101 = split_file_limits(Food101SubsetConfig(**fields))

    assert imagenet == food101 == {"train": 90, "test": 10}
