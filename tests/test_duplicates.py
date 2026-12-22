"""Tests for finding the items two stimulus sets share.

Exclusion keeps two sets from holding the same *reference*, a position
or a filename in the source. Two different references can name the
same picture: a source holding an image twice, or the same image
re-encoded. So two things are measured. Identical bytes are found from
the SHA-256 the manifests carry, without opening an image. A
perceptual hash finds the same picture at another quality, size or
encoding, which no checksum matches. Both are reported by the
``stim_file`` the events file names, so a pair can be looked at.
"""

import importlib.util
import sys

import numpy as np
import pytest
from PIL import Image

from dnndatasets.bids import create_events_files
from dnndatasets.checksums import write_manifest
from dnndatasets.diagnostics.duplicates import (
    find_near_duplicates,
    identical_items,
    near_duplicates,
    perceptual_hashes,
)


def _image(seed, size=64):
    """A reproducible image with structure a hash can read."""
    generator = np.random.default_rng(seed)
    base = generator.integers(0, 255, size=(8, 8, 3), dtype=np.uint8)
    return Image.fromarray(base).resize((size, size), Image.NEAREST)


def _set_with(root, images, split="train", quality=95):
    """A stimulus set holding those images, events and manifest."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text('{"Name": "example"}')
    rows = []
    for index, (name, image) in enumerate(images):
        relative = f"stimuli/{split}/class_0/{name}"
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target, quality=quality)
        rows.append(
            {
                "identity_folder": "class_0",
                "label": 0,
                "category": "class_0",
                "split": split,
                "stim_file": relative,
                "source_ref": f"{split}:{index}",
            }
        )
    create_events_files(
        root, split=split, events_data=rows, category_original_name="label"
    )
    write_manifest(root)
    return root


def test_the_hashes_cover_what_the_events_file_names(tmp_path):
    """The events file says what a set holds, so a stray file in the
    tree is not part of the set and is not hashed."""
    root = _set_with(
        tmp_path / "a", [("0.jpg", _image(1)), ("1.jpg", _image(2))]
    )
    _image(9).save(root / "stimuli" / "train" / "class_0" / "stray.jpg")

    hashes = perceptual_hashes(root)

    assert sorted(hashes) == [
        "stimuli/train/class_0/0.jpg",
        "stimuli/train/class_0/1.jpg",
    ]


def test_the_same_picture_re_encoded_is_a_near_duplicate(tmp_path):
    """The same image at another quality has different bytes and the
    same appearance, which a checksum cannot see."""
    shared = _image(6)
    first = _set_with(tmp_path / "a", [("0.jpg", shared)], quality=95)
    second = _set_with(tmp_path / "b", [("0.jpg", shared)], quality=30)

    assert identical_items(first, second) == []
    found = near_duplicates(first, second, max_distance=4)
    assert [(left, right) for left, right, _ in found] == [
        ("stimuli/train/class_0/0.jpg", "stimuli/train/class_0/0.jpg")
    ]


def test_a_threshold_below_a_pair_excludes_it(tmp_path):
    """The threshold decides what counts as the same picture."""
    first = _set_with(tmp_path / "a", [("0.jpg", _image(8))])
    second = _set_with(tmp_path / "b", [("0.jpg", _image(9))])

    assert near_duplicates(first, second, max_distance=64)
    assert near_duplicates(first, second, max_distance=0) == []


def test_a_match_beyond_the_first_block_is_found(tmp_path):
    """Large sets are compared a block of rows at a time, and a match
    in a later block has to be found as well as one in the first."""
    pictures = [(f"{i}.jpg", _image(100 + i, size=32)) for i in range(300)]
    first = _set_with(tmp_path / "a", pictures)
    second = _set_with(tmp_path / "b", [("x.jpg", _image(100 + 290, size=32))])

    found = near_duplicates(first, second, max_distance=0)

    assert (
        "stimuli/train/class_0/290.jpg",
        "stimuli/train/class_0/x.jpg",
        0,
    ) in found


def test_the_table_lists_each_shared_item_once(tmp_path):
    """The table is what a caller reads: one row per shared pair, with
    its distance and whether the bytes are the same."""
    exact, recoded = _image(10), _image(11)
    first = _set_with(
        tmp_path / "a",
        [("0.jpg", exact), ("1.jpg", recoded), ("2.jpg", _image(12))],
    )
    second = _set_with(
        tmp_path / "b", [("e.jpg", exact), ("r.jpg", recoded)], quality=30
    )
    exact.save(second / "stimuli" / "train" / "class_0" / "e.jpg", quality=95)
    write_manifest(second)

    table = find_near_duplicates(first, second, max_distance=4)

    assert list(table.columns) == ["first", "second", "distance", "identical"]
    rows = {(r.first, r.second): r.identical for r in table.itertuples()}
    assert rows == {
        ("stimuli/train/class_0/0.jpg", "stimuli/train/class_0/e.jpg"): True,
        ("stimuli/train/class_0/1.jpg", "stimuli/train/class_0/r.jpg"): False,
    }


def test_the_perceptual_check_names_its_extra_when_it_is_missing(
    tmp_path, monkeypatch
):
    """The perceptual hash comes from an optional dependency, so its
    absence is reported with how to install it."""
    root = _set_with(tmp_path / "a", [("0.jpg", _image(1))])
    monkeypatch.setitem(sys.modules, "imagehash", None)
    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args: None if name == "imagehash" else real(name, *args),
    )

    with pytest.raises(ImportError, match="--extra duplicates"):
        perceptual_hashes(root)
