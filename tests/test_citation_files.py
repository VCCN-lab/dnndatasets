"""Tests that every constructed set carries its citation material.

The shared download wrapper writes the citation boilerplate under
``sourcedata/citation/`` for every dataset, so a downloader that only
implements its retrieval still produces a set with a BibTeX entry and
a methods paragraph. A dataset without a citation is refused, and
optional metadata fields that a downloader leaves unset are left out.
The wrapper also writes a README that names the dataset and claims no
conformance to the BIDS specification.
"""

from pathlib import Path
from typing import Any, Dict

import pytest

from dnndatasets.base import (
    BaseDatasetDownloader,
    DatasetInfo,
    DownloadConfig,
)


class CitationStub(BaseDatasetDownloader):
    """Writes a stimulus set and nothing else."""

    @property
    def info(self) -> DatasetInfo:
        """Return metadata with a citation and a homepage."""
        return DatasetInfo(
            name="stub",
            description="A set written for the test, not retrieved.",
            citation="Nobody et al. Journal of Nothing, 2026",
            homepage="https://example.invalid/",
            retrieval_modes=("bulk",),
        )

    def download(self, **kwargs: Any) -> Dict[str, Any]:
        """Write a one-image stimulus set and return its directory."""
        root = Path(self.config.data_dir) / "ds-stub"
        (root / "stimuli").mkdir(parents=True, exist_ok=True)
        (root / "dataset_description.json").write_text('{"Name": "stub"}')
        (root / "events_all.tsv").write_text("stim_file\nstimuli/a.jpg\n")
        return {"dataset_dir": str(root)}


@pytest.fixture
def downloader(tmp_path):
    """A stub downloader writing into a temporary directory."""
    return CitationStub(config=DownloadConfig(data_dir=tmp_path))


def test_a_constructed_set_carries_its_citation_material(downloader):
    """A download writes the text, LaTeX and BibTeX citation files, the
    result lists them, and the plain-text boilerplate carries the
    methods paragraph."""
    result = downloader.download()
    citation = Path(result["dataset_dir"]) / "sourcedata" / "citation"

    assert result["citation_files"]
    assert (citation / "boilerplate.tex").is_file()
    assert (citation / "citation.bib").is_file()
    assert "We used" in (citation / "boilerplate.txt").read_text()


class UncitedStub(CitationStub):
    """A dataset whose metadata omits its citation."""

    @property
    def info(self) -> DatasetInfo:
        """Return metadata with no optional fields set."""
        return DatasetInfo(
            name="uncited",
            description="A set whose publisher named no citation.",
            retrieval_modes=("bulk",),
        )


def test_a_dataset_without_a_citation_is_refused(tmp_path):
    """A set whose metadata declares no citation raises, naming the
    citation, since the methods paragraph cites the dataset."""
    with pytest.raises(ValueError, match="citation"):
        UncitedStub(config=DownloadConfig(data_dir=tmp_path)).download()


def test_a_field_the_downloader_leaves_unset_is_not_rendered_as_none():
    """An unset optional field is rendered as an empty string, and a
    field a downloader does set reaches the citation material
    unchanged.

    Every field of ``DatasetInfo`` read here defaults to ``None``, and
    ``getattr`` answers the attribute whenever it exists, so a default
    passed to ``getattr`` never applies. Every shipped dataset sets all
    four fields; a downloader written elsewhere may not, and the wrapper
    runs this on every download.
    """
    from dnndatasets.base import DatasetInfo
    from dnndatasets.citations.auto_save import dataset_info_fields

    sparse = dataset_info_fields(
        DatasetInfo(name="sparse", description="Describes little.")
    )
    set_fields = dataset_info_fields(
        DatasetInfo(
            name="esc50",
            description="Environmental sounds.",
            homepage="https://github.com/karolpiczak/ESC-50",
            version="2.0",
        )
    )

    assert sparse["name"] == "sparse"
    for field in ("homepage", "citation", "license", "version"):
        assert sparse[field] == "", f"{field} came through as None"
    assert set_fields["homepage"] == "https://github.com/karolpiczak/ESC-50"
    assert set_fields["version"] == "2.0"


FORBIDDEN = (
    "BIDS-compliant",
    "BIDS compliant",
    "follows the BIDS",
    "BIDS (Brain Imaging Data Structure) specification",
)


class ReadmeStub(BaseDatasetDownloader):
    """Writes the minimum a stimulus set carries."""

    @property
    def info(self) -> DatasetInfo:
        """Return the stub dataset's metadata."""
        return DatasetInfo(
            name="stub",
            description="A set written for the test, not retrieved.",
            citation="Nobody et al. Journal of Nothing, 2026",
            retrieval_modes=("bulk",),
        )

    def download(self, **kwargs: Any) -> Dict[str, Any]:
        """Write a set holding only a description and an events file."""
        root = Path(self.config.data_dir) / "ds-stub"
        root.mkdir(parents=True, exist_ok=True)
        (root / "dataset_description.json").write_text('{"Name": "stub"}')
        (root / "events_all.tsv").write_text("stim_file\nstimuli/a.jpg\n")
        return {"dataset_dir": str(root)}


@pytest.fixture
def readme_downloader(tmp_path):
    """A stub downloader writing only a description and events."""
    return ReadmeStub(config=DownloadConfig(data_dir=tmp_path))


def test_the_readme_names_the_dataset(readme_downloader):
    """The README names the dataset it describes and claims no
    conformance to the BIDS specification."""
    result = readme_downloader.download()
    readme = (Path(result["dataset_dir"]) / "README").read_text()

    offenders = [phrase for phrase in FORBIDDEN if phrase in readme]
    assert "stub" in readme
    assert offenders == []
