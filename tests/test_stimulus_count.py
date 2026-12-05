"""Tests that every stimulus set reports its size under one name.

A download result carries ``num_stimuli`` next to the key each
downloader names after its own modality: ``num_images`` for Food-101,
ImageNet-1K and ecoset, ``num_clips`` for HMDB51 and UCF101,
``num_samples`` for the audio sets, and ``num_identities`` for
DigiFace, which counts identity folders. A caller comparing two sets
finds the number under one key whatever the dataset.

The count comes from the events files the set was written with, so it
is the number of stimuli on disk. The modality-specific keys stay,
since the examples and the walkthrough read them.
"""

from pathlib import Path
from typing import Any, Dict, Optional

import pytest

from dnndatasets.base import (
    BaseDatasetDownloader,
    DatasetInfo,
    DownloadConfig,
)


def _write_events(root: Path, split: str, rows: int) -> None:
    """Write an events file with a header and ``rows`` stimuli."""
    lines = ["stim_file"] + [
        f"stimuli/{split}/item_{index:04d}.jpg" for index in range(rows)
    ]
    (root / f"events_{split}.tsv").write_text("\n".join(lines) + "\n")


class StubDownloader(BaseDatasetDownloader):
    """Writes a set of a given size and reports it the modality way."""

    rows_per_split: Dict[str, int] = {"train": 3, "test": 2}
    claimed_count: Optional[int] = None
    announce_dataset_dir: bool = True

    @property
    def info(self) -> DatasetInfo:
        """Return metadata for a bulk-only stub dataset."""
        return DatasetInfo(
            name="stub",
            description="A set written for the test, not retrieved.",
            citation="Nobody et al. Journal of Nothing, 2026",
            retrieval_modes=("bulk",),
        )

    def download(self, **kwargs: Any) -> Dict[str, Any]:
        """Write one events file per split and report the image count."""
        root = Path(self.config.data_dir) / "ds-stub"
        root.mkdir(parents=True, exist_ok=True)
        (root / "dataset_description.json").write_text('{"Name": "stub"}')
        written = 0
        for split, rows in self.rows_per_split.items():
            _write_events(root, split, rows)
            written += rows
        if not self.announce_dataset_dir:
            return {"status": "success"}
        claimed = written if self.claimed_count is None else self.claimed_count
        return {"dataset_dir": str(root), "num_images": claimed}


@pytest.fixture
def downloader(tmp_path):
    """A stub downloader writing into a temporary directory."""
    return StubDownloader(config=DownloadConfig(data_dir=tmp_path))


def test_a_result_naming_no_directory_is_left_alone(downloader):
    """A result without ``dataset_dir`` gets no ``num_stimuli``."""
    downloader.announce_dataset_dir = False

    assert "num_stimuli" not in downloader.download()


def test_the_count_is_taken_from_disk_not_from_the_downloader(downloader):
    """The result reports the number of stimuli as ``num_stimuli``,
    summed over the rows of every split's events file, and a
    downloader's own figure does not decide it.

    ImageNet-1K counts the images it attempted, and a source that
    drops items makes that figure differ from what is on disk. The
    events files are what a reader loads, so they are what the count
    describes.
    """
    downloader.claimed_count = 999

    result = downloader.download()

    assert result["num_images"] == 999
    assert result["num_stimuli"] == 5
