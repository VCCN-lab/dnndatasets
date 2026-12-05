"""Tests cutting a DigiFace pool into the splits it was asked for.

The source publishes no splits, so a request naming any asks for its
pool to be cut by ``split_ratios`` under ``random_seed``, and each
events row carries the split its image was assigned to.

Each identity is cut separately, so every split holds images of every
identity, as a recognition split requires.
"""

from dnndatasets.vision.digiface1m72 import (
    DigiFace1M72Downloader,
    DigiFace1M72SubsetConfig,
)


def rows(identities, per_identity):
    """Events rows, as the extraction appends them."""
    return [
        {
            "identifier": identity,
            "identity_folder": f"id_{identity}",
            "image": f"{index:03d}.png",
            "split": "n/a",
        }
        for identity in range(identities)
        for index in range(per_identity)
    ]


def cut(events, **fields):
    """The splits a request cuts, and the rows it labelled."""
    subset_config = DigiFace1M72SubsetConfig()
    for name, value in fields.items():
        setattr(subset_config, name, value)
    constructed = DigiFace1M72Downloader._assign_splits(events, subset_config)
    return constructed, events


def test_a_request_naming_no_splits_cuts_nothing():
    """Without a split request the pool stays whole, and the record
    claims no cut."""
    constructed, events = cut(rows(3, 10))

    assert constructed == []
    assert {row["split"] for row in events} == {"n/a"}


def test_the_requested_splits_are_cut_and_reported():
    """The requested splits are cut and reported as constructed, each
    identity's images divided in the named proportions. That is what
    cutting per identity is for: a face held out of training entirely
    would make the validation split a different task."""
    constructed, events = cut(
        rows(4, 10),
        splits=["train", "validation"],
        split_ratios={"train": 0.8, "validation": 0.2},
        random_seed=17,
    )

    assert constructed == ["train", "validation"]
    for identity in range(4):
        mine = [row for row in events if row["identifier"] == identity]
        held = [row for row in mine if row["split"] == "validation"]
        assert len(mine) == 10
        assert len(held) == 2, identity
        assert {row["split"] for row in mine} == {"train", "validation"}


def test_one_seed_cuts_the_same_way_twice():
    """The same seed assigns every image to the same split again."""

    def labelled(seed):
        """Return the split labels a cut under ``seed`` assigns."""
        events = rows(3, 10)
        cut(
            events,
            splits=["train", "validation"],
            split_ratios={"train": 0.8, "validation": 0.2},
            random_seed=seed,
        )
        return [row["split"] for row in events]

    assert labelled(17) == labelled(17)
    assert labelled(17) != labelled(18)


def test_one_split_takes_the_whole_pool():
    """A pool asked for under one name needs no ratios to divide."""
    constructed, events = cut(rows(2, 10), splits=["train"], random_seed=17)

    assert constructed == ["train"]
    assert {row["split"] for row in events} == {"train"}
