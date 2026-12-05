"""
Integration tests for Food-101 dataset.

These tests actually download small subsets and verify the complete pipeline.
Requires internet connection.
"""

import pytest
import json
from pathlib import Path

from dnndatasets.registry import create_dataset_downloader
from dnndatasets.base import DownloadConfig
from dnndatasets.data_loaders import DNNDatasetLoader
from dnndatasets.vision.food101 import Food101SubsetConfig

pytestmark = [
    pytest.mark.integration,
    pytest.mark.serial,  # Run tests sequentially, not in parallel
]


@pytest.fixture
def download_dir(download_dir_with_cleanup):
    """Use verbose cleanup fixture for progress visibility."""
    return download_dir_with_cleanup


# Test Food-101 download functionality.


@pytest.mark.slow
def test_download_both_splits(download_dir):
    """Both of the splits Food-101 publishes, each holding
    files_per_category items of every named category."""
    subset_config = Food101SubsetConfig(
        categories=["pizza", "sushi"],
        files_per_category=2,  # Minimal for testing
        splits=["train", "test"],
        random_seed=42,
    )

    config = DownloadConfig(
        data_dir=str(download_dir),
        subset_config=subset_config,
    )

    downloader = create_dataset_downloader("food101", config=config)
    dataset_path = downloader.download()["dataset_dir"]

    loader = DNNDatasetLoader(dataset_path)

    # Check both splits
    train_events = loader.load_events("train")
    test_events = loader.load_events("test")

    # files_per_category is a quota per split, not a budget divided
    # between them: dividing is what split_ratios does. So two
    # categories at two files each, over two splits, is eight.
    assert len(train_events) == 4
    assert len(test_events) == 4
    assert len(train_events) and len(test_events)

    # Each named category holds exactly files_per_category items.
    assert train_events["class_name"].nunique() == 2
    category_counts = train_events["class_name"].value_counts()
    assert all(count == 2 for count in category_counts)
    assert set(train_events["class_name"].unique()) == {"pizza", "sushi"}


# Test Food-101 metadata generation.


@pytest.mark.slow
def test_dataset_description(download_dir):
    """Test dataset_description.json content."""
    subset_config = Food101SubsetConfig(
        categories=["pizza", "sushi"],
        files_per_category=3,
        splits=["train"],
    )

    config = DownloadConfig(
        data_dir=str(download_dir),
        subset_config=subset_config,
    )

    downloader = create_dataset_downloader("food101", config=config)
    dataset_path = downloader.download()["dataset_dir"]

    with open(Path(dataset_path) / "dataset_description.json") as f:
        desc = json.load(f)

    # Check required fields
    assert desc["Name"] == "food101"
    # The layout follows BIDS without being a BIDS dataset: no
    # BIDSVersion unless a caller supplies one, and no onset or
    # duration, a stimulus set having no timing.
    assert "BIDSVersion" not in desc
    assert "GeneratedBy" in desc
    assert "License" in desc

    # The record states the specification that was given, under the
    # names provenance.SPECIFICATION_FIELDS writes. An explicit list
    # of categories leaves num_categories unset, so there is no
    # NumCategories to read: the list itself is the record.
    assert "SubsetInfo" in desc
    assert desc["SubsetInfo"]["Categories"] == ["pizza", "sushi"]
    assert desc["SubsetInfo"]["FilesPerCategory"] == 3
    assert desc["SubsetInfo"]["Splits"] == ["train"]
    assert desc["SubsetInfo"]["SplitOrigin"] == {"train": "source:train"}


# Test data loading from Food-101.


@pytest.mark.slow
def test_pytorch_loading(download_dir):
    """Test PyTorch data loading."""
    pytest.importorskip("torch")
    pytest.importorskip("PIL")

    subset_config = Food101SubsetConfig(
        categories=["pizza", "sushi"],
        files_per_category=5,
        splits=["train"],
    )

    config = DownloadConfig(
        data_dir=str(download_dir),
        subset_config=subset_config,
    )

    downloader = create_dataset_downloader("food101", config=config)
    dataset_path = downloader.download()["dataset_dir"]

    loader = DNNDatasetLoader(dataset_path)
    torch_dataset = loader.get_pytorch_dataset(split="train")

    assert len(torch_dataset) == 10

    # Test iteration
    for i in range(len(torch_dataset)):
        image, label = torch_dataset[i]
        assert image is not None
        assert isinstance(label, int)
        assert 0 <= label < 2  # 2 categories


@pytest.mark.slow
def test_label_mapping(download_dir):
    """Test label to index mapping."""
    subset_config = Food101SubsetConfig(
        categories=["pizza", "sushi", "hamburger"],
        files_per_category=3,
        splits=["train"],
    )

    config = DownloadConfig(
        data_dir=str(download_dir),
        subset_config=subset_config,
    )

    downloader = create_dataset_downloader("food101", config=config)
    dataset_path = downloader.download()["dataset_dir"]

    loader = DNNDatasetLoader(dataset_path)
    label_mapping = loader.get_label_mapping("train")

    # The mapping compresses the source's own class ids to a
    # contiguous range, which is what a training loop needs. Food-101
    # writes that id into ``label`` and the name into ``class_name``,
    # so the keys here are the three source ids, the precedence pinned
    # by test_dataset_with_multiple_label_columns.
    assert len(label_mapping) == 3
    assert set(label_mapping.values()) == {0, 1, 2}

    events = loader.load_events("train")
    assert set(label_mapping) == set(events["label"])
    assert set(events["class_name"]) == {"pizza", "sushi", "hamburger"}


@pytest.mark.slow
def test_complete_pipeline(download_dir):
    """Test complete download -> load -> iterate pipeline."""
    subset_config = Food101SubsetConfig(
        categories=["pizza"],
        files_per_category=5,
        splits=["train"],
        random_seed=42,
    )

    config = DownloadConfig(
        data_dir=str(download_dir),
        subset_config=subset_config,
    )

    # Download
    downloader = create_dataset_downloader("food101", config=config)
    dataset_path = downloader.download()["dataset_dir"]

    # Load
    loader = DNNDatasetLoader(dataset_path)

    # Get info
    info = loader.info
    assert info.name == "food101"

    # Get events
    events = loader.load_events("train")
    assert len(events) == 5

    # Get image paths
    image_paths = loader.get_image_paths("train")
    assert len(image_paths) == 5
    assert all(p.exists() for p in image_paths)

    # Get labels. One category was asked for, so every row carries
    # the same class: its Food-101 id in ``label``, its name in
    # ``class_name``.
    labels = loader.get_labels("train")
    assert len(labels) == 5
    assert labels.nunique() == 1
    assert all(name == "pizza" for name in events["class_name"])
