"""
Common integration tests for all datasets.

Tests shared functionality across all datasets:
- BIDS-inspired layout
- Citation generation
- Directory structure
- Error recovery

Each dataset is downloaded once, and every check of the shared layout
reads that one download.

NOTE: These tests run sequentially (not in parallel) to manage disk space.
Each test downloads data, verifies it, then cleans up before the next test.
"""

import pytest
import json
from pathlib import Path
import pandas as pd

from dnndatasets.registry import create_dataset_downloader
from dnndatasets.base import DownloadConfig
from dnndatasets.data_loaders import DNNDatasetLoader
from dnndatasets.vision.imagenet1k import ImageNet1KSubsetConfig
from dnndatasets.vision.food101 import Food101SubsetConfig
from dnndatasets.vision.digiface1m72 import DigiFace1M72SubsetConfig

pytestmark = [
    pytest.mark.integration,
    pytest.mark.serial,  # Run tests sequentially, not in parallel
]


@pytest.fixture
def download_dir(download_dir_with_cleanup):
    """
    Alias for download_dir_with_cleanup fixture.

    This ensures all integration tests use the verbose cleanup fixture
    which shows progress and cleans up after each test.
    """
    return download_dir_with_cleanup


def _first_written_split(loader):
    """Return the first split the set wrote an events file for.

    The loader lists a split for each ``events_<split>.tsv`` present
    and ``all`` for ``events.tsv``, so every split it lists can be
    read.
    """
    splits = loader.info.available_splits
    assert splits, f"{loader.dataset_dir} holds no events file"
    return splits[0]


def _check_description(dataset_dir, dataset_name):
    """Check that dataset_description.json is written and complete."""
    desc_file = dataset_dir / "dataset_description.json"
    assert (
        desc_file.exists()
    ), f"Missing dataset_description.json for {dataset_name}"

    with open(desc_file) as f:
        desc = json.load(f)

    # The layout follows BIDS without being a BIDS dataset, so
    # BIDSVersion is written only when a caller supplies one. Every set
    # carries its own identity and the record of how it was built.
    assert "Name" in desc
    assert "Description" in desc
    assert "GeneratedBy" in desc
    assert "BIDSVersion" not in desc


def _check_events_files(dataset_dir, dataset_name):
    """Check that the events files carry the columns every set has."""
    events_files = list(dataset_dir.glob("events_*.tsv")) + list(
        dataset_dir.glob("events.tsv")
    )
    assert len(events_files) > 0, f"No events files found for {dataset_name}"

    events = pd.read_csv(events_files[0], sep="\t")

    # A stimulus set has no timing, so there is no onset or
    # duration to carry. What identifies a row is the file it names,
    # the split it belongs to, and where it came from in the source.
    required_cols = ["stim_file", "split", "source_ref"]
    for col in required_cols:
        assert col in events.columns, f"Missing column {col} in {dataset_name}"

    assert events["stim_file"].notna().all()
    assert events["source_ref"].notna().all()


def _check_stimuli(dataset_dir, dataset_name):
    """Check that every stimulus sits under stimuli/ and exists."""
    stimuli_dir = dataset_dir / "stimuli"
    assert (
        stimuli_dir.exists()
    ), f"Missing stimuli directory for {dataset_name}"
    assert stimuli_dir.is_dir()

    loader = DNNDatasetLoader(dataset_dir)
    split = _first_written_split(loader)
    events = loader.load_events(split)
    assert all(str(p).startswith("stimuli/") for p in events["stim_file"])

    image_paths = loader.get_image_paths(split)
    assert len(image_paths) > 0
    assert all(
        p.exists() for p in image_paths
    ), f"Some images don't exist for {dataset_name}"


def _check_citations(dataset_dir, dataset_name):
    """Check that the citation files are written and not empty."""
    citation_files = list((dataset_dir / "sourcedata" / "citation").glob("*"))
    assert (
        len(citation_files) > 0
    ), f"No citation files found for {dataset_name}"

    for citation_file in citation_files:
        content = citation_file.read_text()
        assert len(content) > 0, f"Empty citation file: {citation_file}"


def _check_loader(dataset_dir, dataset_name):
    """Check that DNNDatasetLoader reads the set as that dataset."""
    loader = DNNDatasetLoader(dataset_dir)
    assert loader.info.name == dataset_name
    assert len(loader.info.available_splits) > 0


def _check_directory_name(dataset_dir, dataset_name, expected_parts):
    """Check that the directory name states the dataset and selection."""
    dir_name = dataset_dir.name
    assert dir_name.startswith("ds-"), "Directory should start with 'ds-'"
    assert (
        dataset_name in dir_name
    ), f"Dataset name '{dataset_name}' not in directory name"

    for part in expected_parts:
        assert (
            part in dir_name
        ), f"Expected '{part}' in directory name: {dir_name}"


@pytest.mark.slow
@pytest.mark.parametrize(
    "dataset_name,subset_config,expected_parts",
    [
        (
            "imagenet1k",
            ImageNet1KSubsetConfig(
                categories=["n01440764"],
                files_per_category=2,
                splits=["validation"],
            ),
            ["imagenet1k", "cat", "fpc"],
        ),
        (
            "food101",
            Food101SubsetConfig(
                categories=["pizza", "sushi"],
                files_per_category=2,
                splits=["train"],
            ),
            ["food101", "cat", "fpc"],
        ),
        (
            "digiface1m72",
            DigiFace1M72SubsetConfig(num_identities=2, files_per_category=5),
            ["digiface1m72", "ids"],
        ),
    ],
)
def test_a_download_follows_the_shared_layout(
    dataset_name, subset_config, expected_parts, download_dir
):
    """A download writes its description, events files, stimuli and
    citation files, is read by DNNDatasetLoader as that dataset, and
    is named after the dataset and its selection."""
    config = DownloadConfig(
        data_dir=str(download_dir),
        subset_config=subset_config,
    )

    downloader = create_dataset_downloader(dataset_name, config=config)
    dataset_dir = Path(downloader.download()["dataset_dir"])

    _check_description(dataset_dir, dataset_name)
    _check_events_files(dataset_dir, dataset_name)
    _check_stimuli(dataset_dir, dataset_name)
    _check_citations(dataset_dir, dataset_name)
    _check_loader(dataset_dir, dataset_name)
    _check_directory_name(dataset_dir, dataset_name, expected_parts)


# Test error handling and recovery.


@pytest.mark.slow
def test_a_second_download_without_force_is_refused(download_dir):
    """A second download into a finished dataset raises.

    ``check_existing_dataset`` raises unless ``force_download`` is
    set, since a second download into the same directory mixes two
    selections under one ``SubsetInfo``.
    """
    subset_config = Food101SubsetConfig(
        categories=["pizza"],
        files_per_category=3,
        splits=["train"],
        random_seed=42,
    )

    config = DownloadConfig(
        data_dir=str(download_dir),
        subset_config=subset_config,
        force_download=False,
    )

    # First download
    downloader1 = create_dataset_downloader("food101", config=config)
    dataset_path = downloader1.download()["dataset_dir"]

    loader = DNNDatasetLoader(dataset_path)
    assert len(loader.load_events("train")) == 3

    # The same specification again, into the directory it already
    # filled.
    downloader2 = create_dataset_downloader("food101", config=config)
    with pytest.raises(FileExistsError, match="already exists"):
        downloader2.download()

    # Refusing left the finished dataset untouched.
    assert len(DNNDatasetLoader(dataset_path).load_events("train")) == 3
