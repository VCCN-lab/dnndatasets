"""
Pytest configuration and fixtures for dnndatasets tests.

This file contains shared test fixtures that can be used across all test files.
Fixtures are functions that provide test data or set up test environments.
"""

import json
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest


def _resolve_hf_cache_dir(tmp_path_factory):
    """Return the cache directory to use and whether it is persistent.

    ``DNNDATASETS_PERSISTENT_HF_CACHE`` names a directory that is kept
    across runs; otherwise a directory is made under pytest's base
    temporary directory, which pytest rotates by the retention settings
    in pyproject.toml.
    """
    persistent = os.environ.get("DNNDATASETS_PERSISTENT_HF_CACHE")
    if persistent:
        cache_dir = Path(persistent)
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir, True
    return tmp_path_factory.mktemp("hf_cache"), False


def _point_hf_at(cache_dir):
    """Set the HuggingFace cache variables to ``cache_dir`` and return
    the values they held before."""
    original = {
        name: os.environ.get(name) for name in ("HF_HOME", "HF_DATASETS_CACHE")
    }
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_DATASETS_CACHE"] = str(cache_dir / "datasets")
    return original


def _restore_environment(original):
    """Restore environment variables to the values in ``original``,
    removing those that were unset."""
    for name, value in original.items():
        if value is not None:
            os.environ[name] = value
        else:
            os.environ.pop(name, None)


def _size_mb(directory):
    """Return the total size of the files under ``directory`` in MB."""
    total = sum(f.stat().st_size for f in directory.rglob("*") if f.is_file())
    return total / 1024 / 1024


def _remove_hf_cache(cache_dir):
    """Remove a cache directory the session fixture made, reporting its
    size."""
    print(f"\nCleaning up HuggingFace cache: {cache_dir}")
    if cache_dir.exists():
        print(f"   Removing {_size_mb(cache_dir):.1f} MB from cache")
        shutil.rmtree(cache_dir)


@pytest.fixture(scope="session")
def isolated_hf_cache(tmp_path_factory):
    """
    Create an isolated HuggingFace cache directory for tests.

    By default this fixture sets the HuggingFace cache environment
    variables to a directory under pytest's base temporary directory
    and removes it after all tests complete. This keeps tests from
    filling the user's cache directory (~/.cache/huggingface) with
    large datasets.

    If the ``DNNDATASETS_PERSISTENT_HF_CACHE`` environment variable is
    set, the fixture points HF at that path and skips cleanup, so large
    integration downloads (FSD50K, VGGSound, ...) can be resumed across
    reruns.

    Scope is 'session' so all tests share the same cache.

    A session that is interrupted leaves the temporary cache in its
    base temporary directory, which pytest removes when it rotates
    base directories out by ``tmp_path_retention_count``.

    Returns:
        Path: Path to the HuggingFace cache directory.
    """
    cache_dir, persistent = _resolve_hf_cache_dir(tmp_path_factory)
    original = _point_hf_at(cache_dir)

    yield cache_dir

    _restore_environment(original)
    if persistent:
        print(
            f"\nPersistent HuggingFace cache preserved at {cache_dir} "
            f"(DNNDATASETS_PERSISTENT_HF_CACHE set)."
        )
        return
    _remove_hf_cache(cache_dir)


def _report_and_remove(dl_dir):
    """Report the number and size of the files under ``dl_dir``, then
    remove it."""
    file_count = len(list(dl_dir.rglob("*")))
    print("Cleaning up test data:")
    print(f"   Files: {file_count}")
    print(f"   Size: {_size_mb(dl_dir):.2f} MB")
    shutil.rmtree(dl_dir)
    print(f"   Removed {dl_dir}")


@pytest.fixture
def download_dir_with_cleanup(tmp_path, isolated_hf_cache, request):
    """
    Create a temporary directory for downloads with verbose cleanup.

    This fixture:
    - Creates a ``datasets`` directory under the test's ``tmp_path``
    - Uses isolated_hf_cache for HuggingFace data
    - Shows progress during test execution
    - Removes that directory after each test and reports what it held

    Args:
        tmp_path: Pytest's temporary directory fixture
        isolated_hf_cache: Isolated HuggingFace cache fixture
        request: Pytest request object for test info

    Returns:
        Path: Path to the temporary download directory
    """
    dl_dir = tmp_path / "datasets"
    dl_dir.mkdir()

    test_name = request.node.name
    print(f"\n{'=' * 60}")
    print(f"Starting test: {test_name}")
    print(f"Download directory: {dl_dir}")
    print(f"HuggingFace cache: {isolated_hf_cache}")
    print(f"{'=' * 60}\n")

    yield dl_dir

    print(f"\n{'=' * 60}")
    print(f"Test complete: {test_name}")
    if dl_dir.exists():
        _report_and_remove(dl_dir)
    print(f"{'=' * 60}\n")


@pytest.fixture
def temp_dir(tmp_path):
    """
    Return an empty temporary directory for a test.

    The directory is the test's ``tmp_path``, which pytest creates and
    removes by its retention settings.

    Usage in a test:
        def test_something(temp_dir):
            file_path = temp_dir / "test.txt"
            file_path.write_text("content")

    Returns:
        Path: Path to the temporary directory
    """
    return tmp_path


_EVENTS_HEADER = (
    "identifier\timage\tdatabase\tstim_file\tsplit\tidentity_folder\tlabel\n"
)


def _write_identity_set(dataset_dir, identities, database, image_text):
    """Write five mock images per identity under ``stimuli/`` and a
    train events file listing them.

    Each identity gets a folder like ``id_000000`` holding ``00.jpg``
    to ``04.jpg``, whose text is ``image_text`` followed by the
    identity and the image number. Each events row names the identity
    as its identifier and its label.
    """
    stimuli_dir = dataset_dir / "stimuli"
    stimuli_dir.mkdir(parents=True, exist_ok=True)
    with open(dataset_dir / "events_train.tsv", "w") as f:
        f.write(_EVENTS_HEADER)
        for i in range(identities):
            identity_dir = stimuli_dir / f"id_{i:06d}"
            identity_dir.mkdir(exist_ok=True)
            for j in range(5):
                (identity_dir / f"{j:02d}.jpg").write_text(
                    f"{image_text} {i}-{j}"
                )
                f.write(
                    f"{i}\t{j:02d}.jpg\t{database}\t"
                    f"stimuli/id_{i:06d}/{j:02d}.jpg\ttrain\t"
                    f"id_{i:06d}\t{i}\n"
                )


def _write_description(dataset_dir, description):
    """Write ``description`` as the set's dataset_description.json."""
    with open(dataset_dir / "dataset_description.json", "w") as f:
        json.dump(description, f, indent=2)


@pytest.fixture
def mock_dataset_dir(temp_dir):
    """
    Create a mock dataset directory in the BIDS-inspired layout.

    The set holds three identities of five mock images each under
    ``stimuli/``, a dataset_description.json and an events_train.tsv
    describing every image, so functions that read a dataset can be
    tested without a real one.

    Args:
        temp_dir: Uses the temp_dir fixture to create the dataset in

    Returns:
        Path: Path to the mock dataset directory
    """
    dataset_dir = temp_dir / "ds-test-dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    _write_identity_set(dataset_dir, 3, "test", "mock image")
    _write_description(
        dataset_dir,
        {
            "Name": "test-dataset",
            "BIDSVersion": "1.8.0",
            "DatasetType": "raw",
            "Description": "Test dataset for pytest",
            "License": "MIT",
            "Authors": ["Test Author"],
        },
    )
    return dataset_dir


@pytest.fixture
def mock_digiface_dataset(temp_dir):
    """
    Create a mock DigiFace1M-style dataset for testing.

    DigiFace datasets have face images organized by identity. This
    creates ten identities of five images each, as
    ``stimuli/id_000000/00.jpg`` and so on, with a description and a
    train events file.

    Args:
        temp_dir: Uses the temp_dir fixture

    Returns:
        Path: Path to the mock DigiFace dataset
    """
    dataset_dir = temp_dir / "ds-digiface1m72_ids-10"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    _write_identity_set(dataset_dir, 10, "DigiFace1M72", "face image")
    _write_description(
        dataset_dir,
        {
            "Name": "DigiFace1M72",
            "BIDSVersion": "1.8.0",
            "DatasetType": "raw",
            "Description": "Mock DigiFace1M72 dataset for testing",
            "License": "Research Use Only",
            "Authors": ["Microsoft Research"],
            "SubsetInfo": {
                "num_identities": 10,
                "images_per_identity": 5,
                "total_images": 50,
            },
        },
    )
    return dataset_dir


@pytest.fixture
def hub_api(monkeypatch):
    """Stand in for the Hugging Face Hub API client.

    Calling the returned function with a commit installs a client that
    reports that commit as the head of every repository, and returns
    the list of (repository, revision) pairs the client is asked about.
    """
    import dnndatasets.sources as sources

    def install(head):
        """Install a client reporting ``head`` and return its log."""
        asked = []

        class _Info:
            """Hub metadata reporting ``head`` as the current commit."""

            sha = head

        class _Api:
            """A Hub client recording each repository it is asked about."""

            def dataset_info(self, repo_id, **kwargs):
                """Record the repository and revision asked for."""
                asked.append((repo_id, kwargs.get("revision")))
                return _Info()

        monkeypatch.setattr(sources, "_api", lambda: _Api())
        return asked

    return install


class _FakeSplit:
    """What a downloader reads of a Hugging Face split.

    A materialised split answers for a whole column at once and can be
    indexed; a streamed one is only iterable.
    """

    def __init__(self, rows, names, materialised=True):
        """Hold the rows, the label names and whether the split is
        materialised."""
        self._rows = rows
        self._names = names
        self._materialised = materialised

    def __iter__(self):
        """Iterate over the rows in source order."""
        return iter(self._rows)

    @property
    def features(self):
        """Return the label feature carrying the category names."""
        return {"label": SimpleNamespace(names=self._names)}

    def filter(self, predicate, input_columns=None):
        """Keep the rows a predicate accepts.

        The bulk path narrows the split to the selected categories
        this way, handing the predicate the label column alone so that
        Hugging Face does not decode every image to read its label.
        """
        if input_columns is None:
            kept = [row for row in self._rows if predicate(row)]
        else:
            kept = [
                row
                for row in self._rows
                if predicate(*(row[name] for name in input_columns))
            ]
        return _FakeSplit(kept, self._names, self._materialised)

    def __len__(self):
        """Return the number of rows."""
        return len(self._rows)

    def __getitem__(self, column):
        """A materialised split answers for a whole column at once.

        This is what makes the seeded draw affordable: the membership
        of each class is known without reading an image. A streamed
        split cannot do it.
        """
        if not self._materialised:
            raise TypeError("a streamed split has no columns to read")
        return [row[column] for row in self._rows]

    def select(self, indices):
        """The rows at those positions, in that order.

        Only the rows a download keeps are read, so the images of the
        rest are never decoded.
        """
        if not self._materialised:
            raise TypeError("a streamed split cannot be indexed")
        return _FakeSplit(
            [self._rows[index] for index in indices],
            self._names,
            materialised=True,
        )


@pytest.fixture
def fake_split():
    """Return the stand-in for a Hugging Face split.

    ``fake_split(rows, names, materialised=True)`` iterates over
    ``rows`` in source order and names the labels ``names``.
    """
    return _FakeSplit


@pytest.fixture
def write_text():
    """Return a function writing UTF-8 text to a path and returning the
    path, for tests that build published files from inline text."""

    def write(path, text):
        """Write ``text`` to ``path`` and return the path."""
        path.write_text(text, encoding="utf-8")
        return path

    return write


#: The part every set name ends with: ``id-`` and eight hex digits.
REQUEST_ID = re.compile(r"_id-[0-9a-f]{8}$")


@pytest.fixture
def readable_name():
    """Return a function giving a set name without its request id.

    The function asserts that the name ends with the id, so a test
    comparing the readable parts also checks that the id is there.
    """

    def readable(name):
        """Strip the trailing ``_id-<8 hex>`` part of ``name``."""
        name = getattr(name, "name", name)
        assert REQUEST_ID.search(name), f"{name} carries no request id"
        return REQUEST_ID.sub("", name)

    return readable


@pytest.fixture(scope="session", autouse=True)
def builtin_datasets_registered():
    """Register the shipped datasets for every test that asks for one.

    The registry is global and ``register_builtin_datasets`` is safe to
    call repeatedly, so modules that register it themselves are
    unaffected. Each test module can then run on its own:
    ``create_dataset_downloader`` answers None for a name nobody
    registered, and a call on that None raises an ``AttributeError``
    about a missing method.
    """
    from dnndatasets.builtin import register_builtin_datasets

    register_builtin_datasets()
