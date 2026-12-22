"""Tests which column of an events file holds a row's class.

``DNNDatasetLoader.get_labels`` reads the class columns, most specific
first. ``identifier`` is not among them: it is the item's position in
the source split, unique per row, and every dataset writes it, so a
set of three categories and nine images would answer nine labels. A
dataset that carries none of the class columns raises.

Every dataset writes its class name to ``category``; ``label`` in the
vision and video sets and ``target`` in ESC-50 and VGGSound are
numeric. Sets written before ``category`` carry ``class_name``,
``labels`` or ``supercategory``, and sets without any class column
exist on disk, so the sets here are written as plain events files.
"""

import pytest

from dnndatasets.data_loaders import DNNDatasetLoader


def _write_set(root, rows, split="train"):
    """A stimulus set holding those events rows."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text('{"Name": "example"}')
    columns = sorted({key for row in rows for key in row})
    lines = ["\t".join(columns)]
    lines += [
        "\t".join(str(row.get(key, "")) for key in columns) for row in rows
    ]
    (root / f"events_{split}.tsv").write_text("\n".join(lines) + "\n")
    return root


def _vision_rows():
    """Three categories, three images each, as Food-101 writes them."""
    rows = []
    for label, name in enumerate(("pizza", "sushi", "hamburger")):
        for position in range(3):
            rows.append(
                {
                    "identity_folder": name,
                    "label": label,
                    "class_name": name,
                    "split": "train",
                    "identifier": label * 3 + position,
                    "stim_file": f"stimuli/train/{name}/{position}.jpg",
                    "source_ref": f"train:{label * 3 + position}",
                }
            )
    return rows


def test_the_labels_are_the_class_of_each_row(tmp_path):
    """Each row's label is its class index, and nine images of three
    categories are three classes."""
    root = _write_set(tmp_path / "set", _vision_rows())
    loader = DNNDatasetLoader(root)

    labels = list(loader.get_labels("train"))
    mapping = loader.get_label_mapping("train")

    assert labels == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert len(mapping) == 3
    assert set(mapping.values()) == {0, 1, 2}


def test_a_set_carrying_only_a_category_uses_it(tmp_path):
    """AudioSet writes a category and no numeric label."""
    rows = [
        {
            "video_id": "aaa",
            "category": "Speech",
            "split": "eval",
            "source_ref": "aaa@0.0-10.0",
        },
        {
            "video_id": "bbb",
            "category": "Speech",
            "split": "eval",
            "source_ref": "bbb@0.0-10.0",
        },
        {
            "video_id": "ccc",
            "category": "Music",
            "split": "eval",
            "source_ref": "ccc@0.0-10.0",
        },
    ]
    root = _write_set(tmp_path / "set", rows, split="eval")

    labels = list(DNNDatasetLoader(root).get_labels("eval"))

    assert labels == ["Speech", "Speech", "Music"]


def test_a_numeric_target_is_preferred_to_a_name(tmp_path):
    """ESC-50 and VGGSound write both; the numeric one is the target
    a model is trained against."""
    rows = [
        {
            "category": "dog",
            "target": 0,
            "split": "train",
            "source_ref": "1-137-A-0.wav",
        },
        {
            "category": "rain",
            "target": 10,
            "split": "train",
            "source_ref": "1-137-A-10.wav",
        },
    ]
    root = _write_set(tmp_path / "set", rows)

    assert list(DNNDatasetLoader(root).get_labels("train")) == [0, 10]


def test_the_identifier_is_never_the_label(tmp_path):
    """It is the item's position in the source, unique per row. A set
    carrying no class column is refused, and the error says so and
    names the label column and the identifier."""
    rows = [
        {
            "identifier": index,
            "split": "train",
            "stim_file": f"stimuli/{index}.jpg",
            "source_ref": f"train:{index}",
        }
        for index in range(3)
    ]
    root = _write_set(tmp_path / "set", rows)

    with pytest.raises(ValueError) as refused:
        DNNDatasetLoader(root).get_labels("train")

    for named in ("identifier", "label", "No class column"):
        assert named in str(refused.value)
