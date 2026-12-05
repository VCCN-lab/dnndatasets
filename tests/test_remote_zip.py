"""Tests for reading selected entries out of a remote ZIP archive.

Some datasets ship as one very large archive with no per-category
download. ecoset is 154 GiB in a single zip of 1.5 million stored,
ZipCrypto-encrypted entries, and its server honours range requests. A
reader that fetches the central directory once and then only the byte
ranges of the wanted entries turns "download 154 GiB to get ten
categories" into a download proportional to what was asked for.

For a *stored* entry, a byte range is the file, with no compression
window to reconstruct; deflated entries are read from their byte range
and decompressed.

The fetcher is injected, so these tests run against local fixtures with
no network. ``test_reading_one_entry_does_not_fetch_the_whole_archive``
checks that reading one entry fetches its own bytes plus the central
directory, not the archive.
"""

import subprocess
import zipfile
from pathlib import Path

import pytest

_PASSWORD = b"testpw"


def _build_archive(tmp_path, name, *, zip64=False):
    """Create a stored, ZipCrypto-encrypted archive with `zip`.

    Python's zipfile reads encrypted archives but cannot write them, so
    the fixture is built with the command line tool.
    """
    if not _have_zip():
        pytest.skip("the `zip` command line tool is not available")

    tree = tmp_path / f"{name}_tree"
    for category, files in (
        ("0001_man", ("a.jpg", "b.jpg")),
        ("0002_dog", ("c.jpg",)),
    ):
        target = tree / "train" / category
        target.mkdir(parents=True)
        for filename in files:
            (target / filename).write_bytes(
                f"{category}/{filename}".encode("utf-8") * 64
            )
    (tree / "val" / "0001_man").mkdir(parents=True)
    (tree / "val" / "0001_man" / "d.jpg").write_bytes(b"val-payload" * 64)

    archive = tmp_path / f"{name}.zip"
    command = ["zip", "-q", "-r", "-0", "-P", _PASSWORD.decode()]
    if zip64:
        command.append("-fz")
    command.extend([str(archive), "train", "val"])
    subprocess.run(command, cwd=tree, check=True)
    return archive


def _have_zip():
    """Return whether the zip command line tool is installed."""
    from shutil import which

    return which("zip") is not None


def _counting_fetcher(path):
    """Serve byte ranges from a local file, recording what was read."""
    data = Path(path).read_bytes()
    calls = []

    def fetch(start, end):
        """Return the inclusive byte range and record that it was read."""
        calls.append((start, end))
        stop = end + 1
        return data[start:stop]

    fetch.calls = calls
    fetch.total_bytes = lambda: sum(e - s + 1 for s, e in calls)
    fetch.size = len(data)
    return fetch


@pytest.fixture
def archive(tmp_path):
    """A small stored, encrypted test archive."""
    return _build_archive(tmp_path, "plain")


@pytest.fixture
def zip64_archive(tmp_path):
    """A stored, encrypted test archive written in the ZIP64 format."""
    return _build_archive(tmp_path, "big", zip64=True)


def test_entries_lists_every_file_in_the_archive(archive):
    """Listing the entries names every file in the archive, and each
    entry of an encrypted archive reports that it is encrypted."""
    from dnndatasets.remote_zip import RemoteZip

    fetch = _counting_fetcher(archive)
    files = [e for e in RemoteZip(fetch, fetch.size).entries() if not e.is_dir]

    assert {entry.name for entry in files} == {
        "train/0001_man/a.jpg",
        "train/0001_man/b.jpg",
        "train/0002_dog/c.jpg",
        "val/0001_man/d.jpg",
    }
    assert all(entry.is_encrypted for entry in files)


def test_reading_an_entry_returns_the_original_bytes(archive):
    """Reading an entry returns the bytes that were archived."""
    from dnndatasets.remote_zip import RemoteZip

    fetch = _counting_fetcher(archive)
    remote = RemoteZip(fetch, fetch.size)
    entry = next(
        e for e in remote.entries() if e.name == "train/0002_dog/c.jpg"
    )

    expected = zipfile.ZipFile(archive).read(entry.name, pwd=_PASSWORD)

    assert remote.read(entry, pwd=_PASSWORD) == expected


def test_reading_works_for_a_zip64_archive(zip64_archive):
    """Entries of a ZIP64 archive read back intact."""
    from dnndatasets.remote_zip import RemoteZip

    fetch = _counting_fetcher(zip64_archive)
    remote = RemoteZip(fetch, fetch.size)
    entry = next(e for e in remote.entries() if e.name == "val/0001_man/d.jpg")

    expected = zipfile.ZipFile(zip64_archive).read(entry.name, pwd=_PASSWORD)

    assert remote.read(entry, pwd=_PASSWORD) == expected


def test_reading_one_entry_does_not_fetch_the_whole_archive(archive):
    """Reading a single entry fetches its own bytes plus the
    directory, not the size of the archive."""
    from dnndatasets.remote_zip import RemoteZip

    fetch = _counting_fetcher(archive)
    remote = RemoteZip(fetch, fetch.size)
    entries = remote.entries()
    after_listing = fetch.total_bytes()

    entry = next(e for e in entries if e.name == "train/0001_man/a.jpg")
    remote.read(entry, pwd=_PASSWORD)
    for_one_entry = fetch.total_bytes() - after_listing

    assert for_one_entry < fetch.size
    assert for_one_entry < entry.compress_size * 4


def test_a_missing_password_is_reported(archive):
    """Reading an encrypted entry without a password raises."""
    from dnndatasets.remote_zip import RemoteZip

    fetch = _counting_fetcher(archive)
    remote = RemoteZip(fetch, fetch.size)
    entry = next(e for e in remote.entries() if not e.is_dir)

    with pytest.raises(RuntimeError):
        remote.read(entry)


def test_reading_a_deflated_entry_returns_the_original_bytes(tmp_path):
    """Stored and deflated entries in one archive both read back.

    Both video zips on the Hub mix stored and deflated entries, so a
    single clip is taken from either by its byte range.
    """
    from dnndatasets.remote_zip import RemoteZip

    payload = b"deflate me " * 400
    archive_path = tmp_path / "mixed.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("stored.bin", payload, zipfile.ZIP_STORED)
        archive.writestr("deflated.bin", payload, zipfile.ZIP_DEFLATED)

    fetch = _counting_fetcher(archive_path)
    remote = RemoteZip(fetch, fetch.size)
    entries = {entry.name: entry for entry in remote.entries()}

    assert entries["deflated.bin"].compress_type == zipfile.ZIP_DEFLATED
    assert remote.read(entries["deflated.bin"]) == payload
    assert remote.read(entries["stored.bin"]) == payload
