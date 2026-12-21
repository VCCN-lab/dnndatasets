"""Tests for the record of how a stimulus set was constructed.

The specification is what makes a stimulus set reproducible: which
classes were asked for and how they were chosen, how many items per
class, which splits and where each one's items were read from, what
was excluded, and under which seed. The record carries all of these,
so a set can be rebuilt from its own description.

These exercise the record builders directly. ``SubsetInfo`` is the key
``create_dataset_description`` already writes, and the capitalised
field names follow the surrounding BIDS-style metadata; the Python
parameter names are kept verbatim under ``GeneratedBy`` so a set can be
regenerated from them. Both description writers, the one on
``BaseDatasetInfo`` and the one on ``BaseDatasetDownloader``, name the
published repository through ``GeneratedBy[0]["CodeURL"]``.
"""

import dataclasses
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any, Dict

import pytest

from dnndatasets.base import (
    BaseDatasetDownloader,
    BaseDatasetInfo,
    DatasetInfo,
    DownloadConfig,
)
from dnndatasets.provenance import generated_by, subset_info
from dnndatasets.vision.imagenet1k import ImageNet1KSubsetConfig


@pytest.fixture
def config():
    """An ImageNet-1K subset configuration with a random selection, a seed
    and split ratios."""
    return ImageNet1KSubsetConfig(
        category_selection_mode="random",
        random_seed=42,
        num_categories=37,
        files_per_category=8,
        splits=["train", "validation"],
        split_ratios={"train": 0.75, "validation": 0.25},
    )


def test_the_selection_mode_and_seed_are_recorded(config):
    """The record carries the selection mode and the seed, the split
    ratios under SplitRatios, and integer category identifiers as ids,
    not as names. Fields the configuration leaves unset are absent."""
    record = subset_info(config, resolved_categories=[405, 417])

    assert record["SelectionMode"] == "random"
    assert record["RandomSeed"] == 42
    assert record["SplitRatios"] == {"train": 0.75, "validation": 0.25}
    assert record["CategoryIds"] == [405, 417]
    assert "CategoryNames" not in record
    assert "ParentCategory" not in record
    assert "ExcludedDataset" not in record
    assert "SampleFraction" not in record


def test_the_hierarchy_query_is_recorded(config):
    """The record carries the WordNet hierarchy query and names the
    stimulus set whose classes were excluded."""
    config.parent_category = "vehicle"
    config.max_depth = 4
    config.exclude_categories = ["craft"]
    config.minimize_overlap = True
    config.exclude_existing_dataset = "/data/ds-imagenet1k_cat-350_fpc-72"

    record = subset_info(config)

    assert record["ParentCategory"] == "vehicle"
    assert record["MaxDepth"] == 4
    assert record["ExcludeCategories"] == ["craft"]
    assert record["MinimizeOverlap"] is True
    assert record["ExcludedDataset"] == "/data/ds-imagenet1k_cat-350_fpc-72"


def test_generated_by_carries_the_configuration_by_python_name(config):
    """GeneratedBy reports the installed package version, names the
    configuration class and carries the configuration under its Python
    field names."""
    record = generated_by(config)
    configuration = record[0]["Configuration"]

    assert record[0]["Version"] == version("dnndatasets")
    assert record[0]["ConfigurationClass"] == "ImageNet1KSubsetConfig"
    assert configuration["category_selection_mode"] == "random"
    assert configuration["files_per_category"] == 8
    assert configuration["split_ratios"] == {
        "train": 0.75,
        "validation": 0.25,
    }


def test_a_video_selection_is_recorded():
    """The video configs name their fields differently.

    classes, num_classes and clips_per_class are what HMDB51 and
    UCF101 are selected with, and a record that omits them describes a
    set that cannot be rebuilt. Both are selected by the name of the
    class directory inside the archive, so the resolved selection is a
    list of names; recording it under CategoryIds would state that
    those strings identify categories the way ImageNet's integer labels
    do, which they do not.
    """
    from dnndatasets.video.zip_video import VideoZipSubsetConfig

    record = subset_info(
        VideoZipSubsetConfig(
            classes=["throw", "wave"], clips_per_class=2, random_seed=42
        ),
        resolved_categories=["throw", "wave"],
    )

    assert record["Classes"] == ["throw", "wave"]
    assert record["ClipsPerClass"] == 2
    assert record["RandomSeed"] == 42
    assert record["CategoryNames"] == ["throw", "wave"]
    assert "CategoryIds" not in record


def test_a_version_is_reported_without_build_metadata(monkeypatch):
    """A clone that was never installed still records a version.

    _version.py is written by setuptools-scm at build time and is not
    tracked, so a fresh clone has neither it nor distribution metadata,
    and a placeholder version is recorded.
    """
    import importlib.metadata
    import importlib.util

    from dnndatasets.provenance import package_version

    real_find_spec = importlib.util.find_spec

    monkeypatch.setattr(
        importlib.metadata, "packages_distributions", lambda: {}
    )
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: (
            None if name == "dnndatasets._version" else real_find_spec(name)
        ),
    )

    reported = package_version()

    assert reported
    assert "unknown" in reported


def test_the_record_carries_the_identity_count():
    """SubsetInfo records how many identities a DigiFace set asked for.

    DigiFace selects identities, not categories, so the identity count
    is the defining parameter of that selection, and SubsetInfo is the
    record the documentation points a reader at.
    """
    from dnndatasets.provenance import subset_info
    from dnndatasets.vision.digiface1m72 import DigiFace1M72SubsetConfig

    record = subset_info(
        DigiFace1M72SubsetConfig(num_identities=2, files_per_category=5)
    )

    assert record["NumIdentities"] == 2
    assert record["FilesPerCategory"] == 5


REPOSITORY = "https://github.com/VCCN-lab/dnndatasets"


def _stub_info() -> DatasetInfo:
    """Return the metadata both stubs describe."""
    return DatasetInfo(
        name="stub",
        description="A set written for the test, not retrieved.",
        retrieval_modes=("bulk",),
    )


class InfoStub(BaseDatasetInfo):
    """Describes a dataset through ``BaseDatasetInfo`` alone."""

    @property
    def info(self) -> DatasetInfo:
        """Return the stub dataset's metadata."""
        return _stub_info()


class DownloaderStub(BaseDatasetDownloader):
    """Describes a dataset through ``BaseDatasetDownloader``."""

    @property
    def info(self) -> DatasetInfo:
        """Return the stub dataset's metadata."""
        return _stub_info()

    def download(self, **kwargs: Any) -> Dict[str, Any]:
        """Retrieve nothing; the test writes the description only."""
        return {}


@pytest.fixture
def download_config(tmp_path):
    """Return a configuration rooted in the test's directory."""
    return DownloadConfig(data_dir=str(tmp_path))


@pytest.mark.parametrize("stub", [InfoStub, DownloaderStub])
def test_the_written_description_names_the_repository(
    stub, download_config, tmp_path
):
    """The written description's CodeURL is the published repository."""
    dataset_dir = tmp_path / "ds-stub"
    dataset_dir.mkdir()

    writer = stub(download_config)
    description_path = writer.write_dataset_description(dataset_dir)

    payload = json.loads(Path(description_path).read_text())
    assert payload["GeneratedBy"][0]["CodeURL"] == REPOSITORY


def _licensed(stub, license, license_id):
    """``stub`` describing a source distributed under ``license``."""

    class Licensed(stub):
        """The stub with its source's licence stated."""

        @property
        def info(self) -> DatasetInfo:
            """Return the stub's metadata with the licence."""
            return dataclasses.replace(
                _stub_info(),
                license=license,
                license_id=license_id,
                license_url="https://example.org/terms",
            )

    return Licensed


@pytest.mark.parametrize("stub", [InfoStub, DownloaderStub])
@pytest.mark.parametrize(
    "license, license_id, written",
    [
        ("CC BY 4.0", "CC-BY-4.0", "CC-BY-4.0"),
        ("Research Use Only", "custom", "Research Use Only"),
        ("CC-BY (clips vary)", "mixed", "CC-BY (clips vary)"),
    ],
    ids=["spdx", "custom", "mixed"],
)
def test_both_writers_state_the_licence_and_no_bids_version(
    stub, license, license_id, written, download_config, tmp_path
):
    """Both description writers name the source's licence by its SPDX
    identifier where it has one and by its terms otherwise, and leave
    BIDSVersion out, as every set the package writes does."""
    dataset_dir = tmp_path / "ds-stub"
    dataset_dir.mkdir()

    writer = _licensed(stub, license, license_id)(download_config)
    description_path = writer.write_dataset_description(dataset_dir)

    payload = json.loads(Path(description_path).read_text())
    assert payload["License"] == written
    assert "BIDSVersion" not in payload
