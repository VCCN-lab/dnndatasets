"""
Integration tests for DigiFace1M72 dataset.

These tests actually download small subsets and verify the complete pipeline.
Requires internet connection.
"""

import pytest
import json
from pathlib import Path

from dnndatasets.registry import create_dataset_downloader
from dnndatasets.base import DownloadConfig
from dnndatasets.data_loaders import DNNDatasetLoader
from dnndatasets.vision.digiface1m72 import DigiFace1M72SubsetConfig

pytestmark = [
    pytest.mark.integration,
    pytest.mark.serial,  # Run tests sequentially, not in parallel
]


@pytest.fixture
def download_dir(download_dir_with_cleanup):
    """Use verbose cleanup fixture for progress visibility."""
    return download_dir_with_cleanup


def _written_split(loader):
    """Return the split of the one events file the set wrote.

    A request naming no splits writes its pool as ``events.tsv``, the
    split named ``all``; one naming a split writes
    ``events_<split>.tsv``. The loader lists the files present.
    """
    splits = loader.info.available_splits
    assert len(splits) == 1, f"expected one events file, found {splits}"
    return splits[0]


# Test DigiFace1M72 download functionality.


@pytest.mark.slow
def test_download_small_identities(download_dir):
    """A count of identities takes that many, each with
    files_per_category images, and the description records the count."""
    subset_config = DigiFace1M72SubsetConfig(
        num_identities=2,  # Minimal for testing
        files_per_category=2,  # 2 images per identity
        random_seed=42,
    )

    config = DownloadConfig(
        data_dir=str(download_dir),
        subset_config=subset_config,
    )

    downloader = create_dataset_downloader("digiface1m72", config=config)
    dataset_path = downloader.download()["dataset_dir"]

    # Verify dataset
    dataset_dir = Path(dataset_path)
    assert dataset_dir.exists()

    loader = DNNDatasetLoader(dataset_dir)

    events = loader.load_events(_written_split(loader))

    # Two identities at two images each.
    assert len(events) == 4

    # ``identifier`` is the identity id here: the DigiFace-1M72
    # downloader writes the identity into it.
    assert events["identifier"].nunique() == 2

    images_per_id = events.groupby("identifier").size()
    assert all(count == 2 for count in images_per_id)

    # Verify images exist
    for img_path in events["stim_file"]:
        assert (dataset_dir / img_path).exists()

    with open(dataset_dir / "dataset_description.json") as f:
        desc = json.load(f)

    # The layout follows BIDS without being a BIDS dataset: no
    # BIDSVersion unless a caller supplies one, and no onset or
    # duration, a stimulus set having no timing.
    assert desc["Name"] == "digiface1m72"
    assert "BIDSVersion" not in desc
    assert "GeneratedBy" in desc
    assert "License" in desc
    assert desc["SubsetInfo"]["NumIdentities"] == 2


# Test DigiFace1M72 metadata generation.


@pytest.mark.slow
def test_events_file_structure(download_dir):
    """Test events file format."""
    subset_config = DigiFace1M72SubsetConfig(
        num_identities=5,
        files_per_category=5,
    )

    config = DownloadConfig(
        data_dir=str(download_dir),
        subset_config=subset_config,
    )

    downloader = create_dataset_downloader("digiface1m72", config=config)
    dataset_path = downloader.download()["dataset_dir"]

    loader = DNNDatasetLoader(dataset_path)

    events = loader.load_events(_written_split(loader))

    # Check required columns
    required_cols = ["stim_file", "identifier", "split", "source_ref"]
    for col in required_cols:
        assert col in events.columns

    # identifier is the identity id, an integer; identity_folder is
    # the directory name that carries the id_ prefix.
    assert all(events["identity_folder"].str.startswith("id_"))


# Test data loading from DigiFace1M72.


@pytest.mark.slow
def test_pytorch_loading(download_dir):
    """Test PyTorch data loading."""
    pytest.importorskip("torch")
    pytest.importorskip("PIL")

    subset_config = DigiFace1M72SubsetConfig(
        num_identities=5,
        files_per_category=5,
        random_seed=42,
    )

    config = DownloadConfig(
        data_dir=str(download_dir),
        subset_config=subset_config,
    )

    downloader = create_dataset_downloader("digiface1m72", config=config)
    dataset_path = downloader.download()["dataset_dir"]

    loader = DNNDatasetLoader(dataset_path)

    torch_dataset = loader.get_pytorch_dataset(split=_written_split(loader))

    assert len(torch_dataset) == 25  # 5 identities × 5 images

    # Test getting items
    for i in range(min(5, len(torch_dataset))):
        image, label = torch_dataset[i]
        assert image is not None
        assert isinstance(label, int)
        assert 0 <= label < 5  # 5 identities


# Test edge cases specific to DigiFace1M72.


@pytest.mark.slow
def test_reproducibility_with_random_seed(download_dir):
    """Test that random_seed produces reproducible results."""
    subset_config1 = DigiFace1M72SubsetConfig(
        num_identities=5,
        files_per_category=5,
        random_seed=42,
    )

    config1 = DownloadConfig(
        data_dir=str(download_dir / "test1"),
        subset_config=subset_config1,
    )

    downloader1 = create_dataset_downloader("digiface1m72", config=config1)
    dataset_path1 = downloader1.download()["dataset_dir"]

    subset_config2 = DigiFace1M72SubsetConfig(
        num_identities=5,
        files_per_category=5,
        random_seed=42,  # Same seed
    )

    config2 = DownloadConfig(
        data_dir=str(download_dir / "test2"),
        subset_config=subset_config2,
    )

    downloader2 = create_dataset_downloader("digiface1m72", config=config2)
    dataset_path2 = downloader2.download()["dataset_dir"]

    # Load both datasets
    loader1 = DNNDatasetLoader(dataset_path1)
    loader2 = DNNDatasetLoader(dataset_path2)

    events1 = loader1.load_events(_written_split(loader1))
    events2 = loader2.load_events(_written_split(loader2))

    # Should have same identities and order
    assert list(events1["identifier"]) == list(events2["identifier"])
