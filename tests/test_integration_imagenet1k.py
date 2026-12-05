"""
Integration tests for ImageNet1K dataset.

These tests actually download small subsets and verify the complete pipeline.
Requires internet connection.
"""

import pytest
import json
from pathlib import Path

from dnndatasets.registry import create_dataset_downloader
from dnndatasets.base import DownloadConfig
from dnndatasets.data_loaders import DNNDatasetLoader
from dnndatasets.vision.imagenet1k import ImageNet1KSubsetConfig

pytestmark = [
    pytest.mark.integration,
    pytest.mark.serial,  # Run tests sequentially, not in parallel
]


@pytest.fixture
def download_dir(download_dir_with_cleanup):
    """Use verbose cleanup fixture for progress visibility."""
    return download_dir_with_cleanup


# Test ImageNet1K download functionality.


@pytest.mark.slow
def test_download_multiple_splits(download_dir):
    """Test downloading both train and validation splits."""
    subset_config = ImageNet1KSubsetConfig(
        categories=["n01440764"],
        files_per_category=2,  # Minimal for testing
        splits=["train", "validation"],
        random_seed=42,
    )

    config = DownloadConfig(
        data_dir=str(download_dir),
        subset_config=subset_config,
    )

    downloader = create_dataset_downloader("imagenet1k", config=config)
    dataset_path = downloader.download()["dataset_dir"]

    loader = DNNDatasetLoader(dataset_path)

    # Check both splits exist
    assert "train" in loader.info.available_splits
    assert "validation" in loader.info.available_splits

    # Load both
    train_events = loader.load_events("train")
    val_events = loader.load_events("validation")

    assert len(train_events) == 2
    assert len(val_events) == 2


# Test ImageNet1K metadata generation.


def _check_description(dataset_path):
    """Check the description names the dataset and records the
    selection that was given."""
    with open(Path(dataset_path) / "dataset_description.json") as f:
        desc = json.load(f)

    # Check required fields
    assert desc["Name"] == "imagenet1k"
    # The layout follows BIDS without being a BIDS dataset: no
    # BIDSVersion unless a caller supplies one, and no onset or
    # duration, a stimulus set having no timing.
    assert "BIDSVersion" not in desc
    assert "GeneratedBy" in desc
    assert "Description" in desc
    assert "License" in desc

    # The record states the specification that was given, under the
    # names provenance.SPECIFICATION_FIELDS writes. An explicit list
    # of categories leaves num_categories unset, so there is no
    # NumCategories to read; the resolved ids are recorded beside the
    # synsets that were asked for.
    assert "SubsetInfo" in desc
    assert desc["SubsetInfo"]["Categories"] == ["n01440764", "n01443537"]
    assert desc["SubsetInfo"]["FilesPerCategory"] == 2
    assert len(desc["SubsetInfo"]["CategoryIds"]) == 2
    assert desc["SubsetInfo"]["SplitOrigin"] == {
        "validation": "source:validation"
    }


def _check_events(dataset_path):
    """Check two categories at two images each, with the synset
    beside the columns every set has."""
    events = DNNDatasetLoader(dataset_path).load_events("validation")
    assert len(events) == 4
    assert events["class_name"].nunique() == 2
    category_counts = events["class_name"].value_counts()
    assert all(count == 2 for count in category_counts)

    # What matters is that the paths are strings, not which dtype
    # pandas spells that as: pandas 3 answers StringDtype where 2
    # answered object.
    for col in ["stim_file", "synset_id", "split", "source_ref"]:
        assert col in events.columns, f"Missing column: {col}"
    assert events["stim_file"].map(type).eq(str).all()


def _check_citations(dataset_path):
    """Check every citation file names ImageNet."""
    citation_dir = Path(dataset_path) / "sourcedata" / "citation"
    citation_files = list(citation_dir.glob("*"))
    assert len(citation_files) > 0, "No citation files found"
    for citation_file in citation_files:
        assert "imagenet" in citation_file.read_text().lower()


@pytest.mark.slow
def test_dataset_description(download_dir):
    """The description records the selection, each category holds
    files_per_category images, the events carry the synset, and the
    citation files name ImageNet."""
    subset_config = ImageNet1KSubsetConfig(
        categories=["n01440764", "n01443537"],
        files_per_category=2,  # Minimal for testing
        splits=["validation"],
        random_seed=42,
    )

    config = DownloadConfig(
        data_dir=str(download_dir),
        subset_config=subset_config,
    )

    downloader = create_dataset_downloader("imagenet1k", config=config)
    dataset_path = downloader.download()["dataset_dir"]

    _check_description(dataset_path)
    _check_events(dataset_path)
    _check_citations(dataset_path)


# Test data loading from downloaded ImageNet1K datasets.


@pytest.mark.slow
def test_pytorch_loading(download_dir):
    """Test loading with PyTorch."""
    pytest.importorskip("torch")
    pytest.importorskip("PIL")

    subset_config = ImageNet1KSubsetConfig(
        categories=["n01440764"],
        files_per_category=2,  # Minimal for testing
        splits=["validation"],
        random_seed=42,
    )

    config = DownloadConfig(
        data_dir=str(download_dir),
        subset_config=subset_config,
    )

    downloader = create_dataset_downloader("imagenet1k", config=config)
    dataset_path = downloader.download()["dataset_dir"]

    # Load with PyTorch
    loader = DNNDatasetLoader(dataset_path)
    torch_dataset = loader.get_pytorch_dataset(split="validation")

    assert len(torch_dataset) == 2

    # Test getting items
    for i in range(len(torch_dataset)):
        image, label = torch_dataset[i]
        assert image is not None
        assert isinstance(label, int)
        assert 0 <= label < 1  # Only 1 category


@pytest.mark.slow
def test_pytorch_with_transforms(download_dir):
    """Test PyTorch loading with transforms."""
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("PIL")

    from torchvision import transforms

    subset_config = ImageNet1KSubsetConfig(
        categories=["n01440764"],
        files_per_category=3,
        splits=["validation"],
    )

    config = DownloadConfig(
        data_dir=str(download_dir),
        subset_config=subset_config,
    )

    downloader = create_dataset_downloader("imagenet1k", config=config)
    dataset_path = downloader.download()["dataset_dir"]

    # Define transforms
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
        ]
    )

    loader = DNNDatasetLoader(dataset_path)
    torch_dataset = loader.get_pytorch_dataset(
        split="validation", transform=transform
    )

    # Test transformed output
    image, label = torch_dataset[0]
    assert image.shape == (3, 224, 224)  # C, H, W


@pytest.mark.slow
def test_tensorflow_loading(download_dir):
    """Test loading with TensorFlow."""
    pytest.importorskip("tensorflow")
    pytest.importorskip("PIL")

    from PIL import Image

    subset_config = ImageNet1KSubsetConfig(
        categories=["n01440764"],
        files_per_category=5,
        splits=["validation"],
    )

    config = DownloadConfig(
        data_dir=str(download_dir),
        subset_config=subset_config,
    )

    downloader = create_dataset_downloader("imagenet1k", config=config)
    dataset_path = downloader.download()["dataset_dir"]

    # Create actual images first
    loader = DNNDatasetLoader(dataset_path)
    events = loader.load_events("validation")

    for img_path in events["stim_file"]:
        full_path = Path(dataset_path) / img_path
        if not full_path.exists() or full_path.stat().st_size == 0:
            # Create a real image
            img = Image.new("RGB", (100, 100), color="red")
            img.save(full_path)

    # Load with TensorFlow
    tf_dataset = loader.get_tensorflow_dataset(
        split="validation", batch_size=2
    )

    # Test iteration
    batch_count = 0
    for images, labels in tf_dataset.take(3):
        batch_count += 1
        assert images.shape[0] <= 2  # batch size
        assert images.shape[1:] == (224, 224, 3)  # default size

    assert batch_count > 0
