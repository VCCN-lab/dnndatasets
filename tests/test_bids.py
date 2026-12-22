"""
Tests for dnndatasets.bids module.

BIDS (Brain Imaging Data Structure) is a standard for organizing datasets.
Even though it was originally designed for brain imaging, we use it for
organizing any kind of stimulus dataset (images, audio, etc.).

A BIDS dataset has:
- dataset_description.json: Metadata about the dataset
- stimuli/: Directory with the actual data files
- events_*.tsv: Metadata about each file (tab-separated values)
- events_*.json: Description of the columns in the TSV files

This file tests all the utilities for creating and validating BIDS structures.
"""

import json

import pytest

from dnndatasets.bids import (
    create_bids_structure,
    create_dataset_description,
    write_dataset_description,
    create_events_metadata,
    create_events_files,
    validate_bids_structure,
    get_bids_summary,
)

# Tests for creating BIDS directory structures. These test the function
# that creates the folder structure of a BIDS-inspired dataset.


def test_create_basic_bids_structure(temp_dir):
    """
    Test creating a basic BIDS structure.

    At minimum, a BIDS dataset needs a root directory. Creating the
    structure where the directory already exists keeps what it holds.
    """
    dataset_dir = temp_dir / "ds-test"
    existing_dir = temp_dir / "ds-existing"
    existing_dir.mkdir()
    (existing_dir / "existing.txt").write_text("content")

    structure = create_bids_structure(dataset_dir)
    create_bids_structure(existing_dir)

    assert structure["root"] == dataset_dir
    assert dataset_dir.is_dir()
    assert existing_dir.is_dir()
    assert (existing_dir / "existing.txt").exists()


def test_create_bids_structure_all_options(temp_dir):
    """
    Test creating BIDS structure with all optional directories.

    A full BIDS dataset might have both stimuli and derivatives.
    """
    dataset_dir = temp_dir / "ds-test"

    # Create complete structure
    structure = create_bids_structure(
        dataset_dir, create_stimuli_dir=True, create_derivatives_dir=True
    )

    # Verify all directories exist
    assert "root" in structure
    assert "stimuli" in structure
    assert "derivatives" in structure
    assert all(path.exists() for path in structure.values())


# Tests for creating dataset_description.json files. The
# dataset_description.json file contains metadata about the dataset: - Name,
# description, authors - License, version - BIDS version - etc.


def test_create_full_dataset_description():
    """
    Test creating a complete dataset description with all fields.

    This tests that we can provide all optional information.
    """
    # Create complete description
    desc = create_dataset_description(
        name="test-dataset",
        description="A test dataset",
        authors=["Author 1", "Author 2"],
        license="MIT",
        homepage="https://example.com",
        citation="Test et al. 2024",
        version="1.0",
    )

    # Verify all fields are present
    assert desc["Name"] == "test-dataset"
    assert desc["Authors"] == ["Author 1", "Author 2"]
    assert desc["License"] == "MIT"
    assert desc["DatasetVersion"] == "1.0"

    # Verify homepage is in references
    assert "ReferencesAndLinks" in desc
    assert "https://example.com" in desc["ReferencesAndLinks"]

    # Verify citation is stored
    assert "HowToAcknowledge" in desc
    assert "Test et al. 2024" in desc["HowToAcknowledge"]


def test_write_dataset_description(temp_dir):
    """
    Test creating a minimal dataset description and writing it to a file.

    The description should be saved as a properly formatted
    JSON file named 'dataset_description.json'.

    The layout follows BIDS without being a BIDS dataset: there are
    no subjects, sessions or runs, and SubsetInfo is not in the
    specification. BIDSVersion and DatasetType are therefore named
    only when a caller gives them a value.
    """
    # Create description
    desc = create_dataset_description(
        name="test-dataset", description="A test dataset"
    )
    assert "BIDSVersion" not in desc
    assert "DatasetType" not in desc

    # Write to file
    desc_path = write_dataset_description(temp_dir, desc)

    # Verify file was created
    assert desc_path.exists()
    assert desc_path.name == "dataset_description.json"

    # Verify content is valid JSON and matches
    with open(desc_path) as f:
        loaded_desc = json.load(f)

    assert loaded_desc["Name"] == "test-dataset"
    assert loaded_desc["Description"] == "A test dataset"


# Tests for creating events files. Events files describe each stimulus (image,
# audio, etc.) in the dataset. There are two files: - events_*.tsv: The actual
# data (tab-separated) - events_*.json: Description of what each column means


def test_create_events_metadata():
    """
    Test creating metadata for events files.

    The JSON sidecar file describes what each column in the
    TSV file means.
    """
    # Create metadata
    metadata = create_events_metadata()

    # Verify standard columns are described
    assert "identifier" in metadata
    assert "image" in metadata
    assert "stim_file" in metadata

    # Verify each column has proper structure
    assert "Description" in metadata["identifier"]
    assert "LongName" in metadata["identifier"]


def test_create_events_files_with_data(temp_dir):
    """
    Test creating events files, empty and with data.

    Empty files create the structure to fill in later; the normal use
    case writes rows describing each image.
    """
    (temp_dir / "empty").mkdir()
    empty = create_events_files(
        temp_dir / "empty", split="train", category_original_name="label"
    )
    assert empty["json"].name == "events_train.json"
    assert empty["tsv"].name == "events_train.tsv"
    assert empty["json"].exists()
    assert empty["tsv"].exists()

    events_data = [
        {
            "identifier": index,
            "image": f"0{index}.jpg",
            "database": "test",
            "stim_file": f"stimuli/id_00000{index}/0{index}.jpg",
            "split": "train",
            "identity_folder": f"id_00000{index}",
            "label": index,
            "category": f"id_00000{index}",
        }
        for index in range(2)
    ]
    files = create_events_files(
        temp_dir,
        split="train",
        events_data=events_data,
        category_original_name="label",
    )

    with open(files["tsv"]) as f:
        lines = f.readlines()

    # Should have header + 2 data rows
    assert len(lines) == 3
    assert "identifier" in lines[0]
    assert "id_000000" in lines[1]
    assert "id_000001" in lines[2]


def test_the_sidecar_describes_the_category_and_its_source_name(temp_dir):
    """The events sidecar describes ``category`` and names what the
    source dataset calls it."""
    files = create_events_files(
        temp_dir,
        split="train",
        events_data=[{"stim_file": "stimuli/train/a/0.jpg", "category": "a"}],
        category_original_name="label",
    )

    category = json.loads(files["json"].read_text())["category"]

    assert category["LongName"] == "Category"
    assert category["OriginalName"] == "label"
    assert category["Description"]


def test_the_given_column_descriptions_are_kept(temp_dir):
    """Descriptions passed for other columns are written beside the
    category's."""
    described = {"stim_file": {"LongName": "Stimulus", "Description": "x"}}

    files = create_events_files(
        temp_dir,
        split="train",
        events_data=[{"stim_file": "stimuli/a/0.jpg", "category": "a"}],
        metadata=described,
        category_original_name="concept",
    )

    sidecar = json.loads(files["json"].read_text())
    assert sidecar["stim_file"] == described["stim_file"]
    assert sidecar["category"]["OriginalName"] == "concept"


def test_an_events_file_without_rows_has_a_category_column(temp_dir):
    """The header of an empty events file names ``category``."""
    files = create_events_files(
        temp_dir, split="train", category_original_name="label"
    )

    header = files["tsv"].read_text().splitlines()[0].split("\t")
    assert "category" in header


def test_a_row_without_a_category_is_refused(temp_dir):
    """Every row names its category."""
    with pytest.raises(ValueError, match="category"):
        create_events_files(
            temp_dir,
            split="train",
            events_data=[{"stim_file": "stimuli/a/0.jpg"}],
            category_original_name="label",
        )


def test_the_source_name_of_the_category_is_required(temp_dir):
    """An events file is not written without the source's name for
    the category."""
    with pytest.raises(TypeError, match="category_original_name"):
        create_events_files(
            temp_dir,
            split="train",
            events_data=[{"stim_file": "stimuli/a/0.jpg", "category": "a"}],
        )


# Tests for validating BIDS structures. These functions check if a directory is
# a valid BIDS dataset. They look for required files and check their format.


def test_validate_valid_bids_structure(temp_dir):
    """
    Test validating a correctly structured BIDS dataset.

    A valid dataset should pass all checks.
    """
    # Create a proper BIDS dataset
    dataset_dir = temp_dir / "ds-test"
    dataset_dir.mkdir()

    # Create required dataset_description.json
    desc = create_dataset_description(name="test-dataset", description="Test")
    write_dataset_description(dataset_dir, desc)

    # Validate the structure
    result = validate_bids_structure(dataset_dir)

    # Should be marked as valid
    assert result["valid"] is True

    # Should have found the required file
    assert "dataset_description.json" in result["files_found"]

    # Should have no errors
    assert len(result["errors"]) == 0


def test_a_written_description_draws_no_warning(temp_dir):
    """A description as the package writes it, without BIDSVersion,
    in a set holding stimuli, is valid and draws no warning."""
    dataset_dir = temp_dir / "ds-test"
    (dataset_dir / "stimuli").mkdir(parents=True)
    desc = create_dataset_description(name="test-dataset", description="Test")
    write_dataset_description(dataset_dir, desc)

    result = validate_bids_structure(dataset_dir)

    assert result["valid"] is True
    assert result["warnings"] == []


def test_validate_missing_description(temp_dir):
    """
    Test validating a BIDS dataset without description file, and a
    directory that does not exist.

    Both fail validation, because dataset_description.json is
    required, and the missing file is named.
    """
    dataset_dir = temp_dir / "ds-test"
    dataset_dir.mkdir()

    result = validate_bids_structure(dataset_dir)
    absent = validate_bids_structure(temp_dir / "does-not-exist")

    assert result["valid"] is False
    assert len(result["errors"]) > 0
    error_text = " ".join(result["errors"]).lower()
    assert "dataset_description.json" in error_text or "missing" in error_text
    assert absent["valid"] is False


def test_get_bids_summary(mock_dataset_dir):
    """
    Test getting a summary of a BIDS dataset.

    The summary should include:
    - Path, name
    - Whether it exists
    - What directories it has
    - How many files it contains

    Args:
        mock_dataset_dir: Pytest fixture with complete mock dataset
    """
    # Get summary of the mock dataset
    summary = get_bids_summary(mock_dataset_dir)

    # Verify basic info
    assert summary["exists"] is True
    assert summary["name"] == mock_dataset_dir.name
    assert summary["path"] == mock_dataset_dir

    # Verify it detected the stimuli directory
    assert summary["has_stimuli"] is True

    # Verify it read the dataset description
    assert "dataset_description" in summary
    assert summary["dataset_description"]["Name"] == "test-dataset"
