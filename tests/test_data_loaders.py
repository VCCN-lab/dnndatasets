"""
Tests for data loading functionality in DNNDatasets.

This module tests the DNNDatasetLoader class and associated helper functions
for loading datasets into PyTorch and TensorFlow pipelines.
"""

import json
import pytest
from pathlib import Path
import pandas as pd

from dnndatasets.data_loaders import (
    DNNDatasetInfo,
    DNNDatasetLoader,
    load_dataset_info,
    load_events,
)

_DESCRIPTION = {
    "Name": "TestDataset",
    "BIDSVersion": "1.0.0",
    "Description": "A test dataset for unit testing",
    "License": "CC0",
    "Authors": ["Test Author"],
    "SubsetInfo": {
        "num_identities": 10,
        "files_per_identity": 5,
    },
}


def _write_split(dataset_dir, split, identities, image_prefix, labels):
    """Write a split's events file, five images per identity, and touch
    every stimulus file it names."""
    identities = list(identities)
    count = len(identities) * 5
    stim_files = [
        f"stimuli/id_{i:06d}/{image_prefix}_{j:03d}.jpg"
        for i in identities
        for j in range(5)
    ]
    events = pd.DataFrame(
        {
            "onset": [0.0] * count,
            "duration": [1.0] * count,
            "stim_file": stim_files,
            "identifier": [
                f"id_{i:06d}" for i in identities for _ in range(5)
            ],
            "label": labels,
            "category": ["cat_a"] * (count // 2) + ["cat_b"] * (count // 2),
        }
    )
    events.to_csv(dataset_dir / f"events_{split}.tsv", sep="\t", index=False)
    for name in stim_files:
        path = dataset_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


@pytest.fixture
def mock_dataset_dir(tmp_path):
    """Create a mock dataset directory structure for testing.

    The train split holds ten identities and the val split four, five
    empty image files each. label is the identity index, which is what
    DigiFace writes as the class of a row; identifier names the
    identity itself.
    """
    dataset_dir = tmp_path / "ds-test_split-train"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    with open(dataset_dir / "dataset_description.json", "w") as f:
        json.dump(_DESCRIPTION, f, indent=2)

    _write_split(
        dataset_dir,
        "train",
        range(10),
        "image",
        [i for i in range(10) for _ in range(5)],
    )
    _write_split(
        dataset_dir,
        "val",
        range(10, 14),
        "image_val",
        [i for i in range(4) for _ in range(5)],
    )
    return dataset_dir


# Test DNNDatasetInfo class.


def test_load_metadata(mock_dataset_dir):
    """Dataset metadata is read from the description, the available
    splits are detected from the events files, and both appear in the
    string representation."""
    info = DNNDatasetInfo(mock_dataset_dir)

    assert info.name == "TestDataset"
    assert info.description == "A test dataset for unit testing"
    assert info.bids_version == "1.0.0"
    assert info.license == "CC0"
    assert "Test Author" in info.authors
    assert info.subset_info["num_identities"] == 10
    assert "train" in info.available_splits
    assert "val" in info.available_splits
    assert "TestDataset" in repr(info)
    assert "train" in repr(info) or "val" in repr(info)


def test_missing_dataset_description(tmp_path):
    """Test error handling for missing dataset_description.json."""
    with pytest.raises(
        FileNotFoundError, match="Dataset description not found"
    ):
        DNNDatasetInfo(tmp_path)


# Test DNNDatasetLoader class.


def test_init(mock_dataset_dir):
    """A loader initialised from a string path reads the directory as a
    path and starts with an empty events cache."""
    loader = DNNDatasetLoader(str(mock_dataset_dir))

    assert loader.dataset_dir == Path(mock_dataset_dir)
    assert loader.info.name == "TestDataset"
    assert isinstance(loader._events_cache, dict)


def test_init_missing_directory():
    """Test error handling for missing dataset directory."""
    with pytest.raises(FileNotFoundError, match="Dataset directory not found"):
        DNNDatasetLoader("/path/to/nonexistent/dataset")


def test_load_events_caching(mock_dataset_dir):
    """Events are cached after the first load, and a forced reload
    bypasses the cache and reads the same content."""
    loader = DNNDatasetLoader(mock_dataset_dir)

    events1 = loader.load_events("train")
    events2 = loader.load_events("train")
    events3 = loader.load_events("train", force_reload=True)

    assert events1 is events2
    assert "train" in loader._events_cache
    assert events3 is not events1
    assert len(events3) == len(events1)


def test_get_image_paths(mock_dataset_dir):
    """Test getting image paths for a split."""
    loader = DNNDatasetLoader(mock_dataset_dir)
    paths = loader.get_image_paths("train")

    assert len(paths) == 50
    assert all(isinstance(p, Path) for p in paths)
    assert all(p.exists() for p in paths)


# Test PyTorch dataset integration.


def test_get_pytorch_dataset(mock_dataset_dir):
    """A PyTorch dataset holds one item per events row, yields an image
    and an integer label, applies a transform it is given, and returns
    the image path on request."""
    pytest.importorskip("torch")
    pytest.importorskip("PIL")
    from PIL import Image

    stimuli = mock_dataset_dir / "stimuli" / "id_000000"
    test_img_path = stimuli / "image_000.jpg"
    Image.new("RGB", (100, 100), color="red").save(test_img_path)

    def simple_transform(img):
        """Resize an image to 50 by 50 pixels."""
        return img.resize((50, 50))

    loader = DNNDatasetLoader(mock_dataset_dir)
    dataset = loader.get_pytorch_dataset(split="train")
    image, label = dataset[0]
    transformed, _ = loader.get_pytorch_dataset(
        split="train", transform=simple_transform
    )[0]
    _, _, path = loader.get_pytorch_dataset(split="train", return_path=True)[0]

    assert len(dataset) == 50
    assert isinstance(image, Image.Image)
    assert isinstance(label, int)
    assert 0 <= label < 10
    assert transformed.size == (50, 50)
    assert isinstance(path, str)
    assert "image_000.jpg" in path


# Test TensorFlow dataset integration.


def test_get_tensorflow_dataset(mock_dataset_dir):
    """A TensorFlow dataset batches images at 224 by 224 by default and
    at the size it is given otherwise."""
    pytest.importorskip("tensorflow")
    pytest.importorskip("PIL")
    from PIL import Image

    for path in (mock_dataset_dir / "stimuli").rglob("image_0*.jpg"):
        Image.new("RGB", (100, 100), color="red").save(path)

    loader = DNNDatasetLoader(mock_dataset_dir)
    default = loader.get_tensorflow_dataset(split="train", batch_size=10)
    custom = loader.get_tensorflow_dataset(
        split="train", batch_size=5, image_size=(128, 128)
    )

    for images, _ in default.take(1):
        assert images.shape[0] <= 10
        assert images.shape[1:] == (224, 224, 3)
    for images, _ in custom.take(1):
        assert images.shape[1:] == (128, 128, 3)


# Test convenience functions.


def test_load_events_function(mock_dataset_dir):
    """The convenience functions read a set's info and a split's
    events."""
    info = load_dataset_info(mock_dataset_dir)
    events = load_events(mock_dataset_dir, "train")

    assert isinstance(info, DNNDatasetInfo)
    assert info.name == "TestDataset"
    assert isinstance(events, pd.DataFrame)
    assert len(events) == 50
