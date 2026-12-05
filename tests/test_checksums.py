"""Tests for the manifest a written stimulus set carries.

A set records where its items came from (the source revision, and
each item's position or filename in that source). The manifest records
the bytes that were written: one row per file the set holds, with the
file's size and the SHA-256 of its contents. It is written last, so it
covers everything else the set carries, including the record and the
citation material, and a set that was truncated by a full disk,
half-copied between machines or edited afterwards fails to verify. It
also makes a rebuild comparable to the set it was rebuilt from.

The published archives a dataset fetches are a separate matter: most
are read by byte range or discarded after extraction, so there is
nothing left to hash. Where one is kept inside the set it is under
``sourcedata/`` and the manifest covers it like any other file.
"""

import hashlib
from pathlib import Path
from typing import Any, Dict

import pytest

from dnndatasets.base import (
    BaseDatasetDownloader,
    DatasetInfo,
    DownloadConfig,
)
from dnndatasets.checksums import (
    MANIFEST,
    read_manifest,
    sha256_of,
    verify_manifest,
    write_manifest,
)

_IMAGE = b"\xff\xd8\xff\xe0jpeg-bytes"


@pytest.fixture
def written_set(tmp_path):
    """A stimulus set as a download leaves it."""
    root = tmp_path / "ds-example"
    stimuli = root / "stimuli" / "train" / "cat"
    stimuli.mkdir(parents=True)
    (stimuli / "0000000.jpg").write_bytes(_IMAGE)
    (root / "events_train.tsv").write_text("source_ref\ntrain:0\n")
    (root / "dataset_description.json").write_text('{"Name": "example"}')
    return root


def test_a_files_digest_is_the_sha256_of_its_bytes(tmp_path):
    """A file's digest is the SHA-256 of its bytes, whether it is read
    whole or in small chunks."""
    path = tmp_path / "payload"
    payload = _IMAGE * 5000
    path.write_bytes(payload)

    assert sha256_of(path) == hashlib.sha256(payload).hexdigest()
    assert sha256_of(path, chunk_size=64) == (
        hashlib.sha256(payload).hexdigest()
    )


def test_every_file_the_set_holds_is_listed(written_set):
    """The manifest lists every file the set holds, by its path
    relative to the set, with its size beside its digest. The set is
    identified by what it holds and not by where it sits, so a set
    moved or copied elsewhere still verifies."""
    write_manifest(written_set)

    listed = read_manifest(written_set)

    assert set(listed) == {
        "dataset_description.json",
        "events_train.tsv",
        "stimuli/train/cat/0000000.jpg",
    }
    image = listed["stimuli/train/cat/0000000.jpg"]
    assert image.sha256 == hashlib.sha256(_IMAGE).hexdigest()
    assert image.size == len(_IMAGE)


def test_a_file_whose_contents_changed_is_named(written_set):
    """A file replaced by different bytes of the same length is named
    as changed."""
    write_manifest(written_set)
    item = written_set / "stimuli" / "train" / "cat" / "0000000.jpg"
    item.write_bytes(b"\xff\xd8\xff\xe0JPEG-BYTES")

    assert verify_manifest(written_set) == {
        "stimuli/train/cat/0000000.jpg": "changed"
    }


def test_a_file_the_set_no_longer_holds_is_named(written_set):
    """A listed file that has been removed is named as missing."""
    write_manifest(written_set)
    (written_set / "stimuli" / "train" / "cat" / "0000000.jpg").unlink()

    assert verify_manifest(written_set) == {
        "stimuli/train/cat/0000000.jpg": "missing"
    }


def test_a_file_the_manifest_does_not_list_is_named(written_set):
    """A set with an extra file in it is not the set that was built,
    whoever put the file there."""
    write_manifest(written_set)
    (written_set / "stimuli" / "train" / "cat" / "0000001.jpg").write_bytes(
        _IMAGE
    )

    assert verify_manifest(written_set) == {
        "stimuli/train/cat/0000001.jpg": "unlisted"
    }


def test_a_set_carrying_no_manifest_is_refused(written_set):
    """Verifying a set that carries no manifest raises."""
    with pytest.raises(ValueError, match="no manifest"):
        verify_manifest(written_set)


class ManifestStub(BaseDatasetDownloader):
    """Writes a small set, the way a downloader leaves one."""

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
        """Write a one-image set with its description and events file."""
        root = Path(self.config.data_dir) / "ds-stub"
        (root / "stimuli").mkdir(parents=True, exist_ok=True)
        (root / "stimuli" / "0000000.jpg").write_bytes(_IMAGE)
        (root / "dataset_description.json").write_text('{"Name": "stub"}')
        (root / "events_train.tsv").write_text(
            "stim_file\nstimuli/0000000.jpg\n"
        )
        return {"dataset_dir": str(root), "num_images": 1}


def test_a_download_leaves_a_manifest_behind(tmp_path):
    """The shared download wrapper leaves a manifest that verifies. The
    README and the citation material are written by the same wrapper,
    so the manifest goes last or it lists neither."""
    downloader = ManifestStub(config=DownloadConfig(data_dir=tmp_path))

    result = downloader.download()
    listed = read_manifest(result["dataset_dir"])

    assert verify_manifest(result["dataset_dir"]) == {}
    assert "README" in listed
    assert "sourcedata/citation/citation.bib" in listed


def test_the_manifest_is_in_place_before_version_control(
    tmp_path, monkeypatch
):
    """A set placed under version control commits what is there at
    that moment, and a manifest written afterwards would be left
    uncommitted."""
    from dnndatasets import base

    seen = {}

    def record(dataset_dir, configuration=None):
        """Record whether the manifest exists when version control starts."""
        seen["manifest"] = (Path(dataset_dir) / MANIFEST).is_file()

    monkeypatch.setattr(base, "place_under_version_control", record)
    downloader = ManifestStub(
        config=DownloadConfig(data_dir=tmp_path, version_control=True)
    )

    downloader.download()

    assert seen["manifest"] is True
