"""Tests for the ecoset downloader.

ecoset is 1.5 million images over 565 basic-level categories, chosen to
reflect the objects people name and encounter, which is why it is used
to train more brain-like networks. It ships as one 154 GiB
password-protected archive with no per-category download, so the
downloader reads it over range requests.

Two things are pinned here. The selection logic, which decides what a
subset means before a byte is fetched, and the gate: the archive's
password is issued only after reading the licence, so a download
without one has to refuse before it contacts the server.

The archive itself is never touched. Reading it needs a credential that
only a person who accepted the licence can have, so these tests cover
the parts that do not.
"""

from pathlib import Path

import pytest

_ENTRY_NAMES = [
    "train/",
    "train/0001_man/",
    "train/0001_man/bing_man_0275.jpg",
    "train/0001_man/flickr_man_0107.jpg",
    "train/0002_dog/flickr_dog_0001.jpg",
    "train/0003_tree/bing_tree_0044.jpg",
    "val/0001_man/val_man_0001.jpg",
    "test/0002_dog/test_dog_0009.jpg",
]


@pytest.fixture
def entries():
    """Stand-ins for central directory entries, names only."""
    from dnndatasets.remote_zip import ZipEntry

    return [
        ZipEntry(
            name=name,
            header_offset=index * 1000,
            compress_size=100,
            file_size=100,
            compress_type=0,
            flag_bits=1,
            crc=0,
        )
        for index, name in enumerate(_ENTRY_NAMES)
    ]


def test_entry_names_split_into_split_category_and_file():
    """An archive entry name splits into split, category and file."""
    from dnndatasets.vision.ecoset import parse_entry_name

    parsed = parse_entry_name("train/0001_man/bing_man_0275.jpg")

    assert parsed == ("train", "0001_man", "bing_man_0275.jpg")


@pytest.mark.parametrize("name", ["train/0001_man/", "ecoset/notes.txt"])
def test_entries_that_are_not_images_are_skipped(name):
    """Entries that are not images parse to None."""
    from dnndatasets.vision.ecoset import parse_entry_name

    assert parse_entry_name(name) is None


def test_categories_are_discovered_from_the_directory(entries):
    """Categories are read from the entry directories of a split."""
    from dnndatasets.vision.ecoset import categories_in

    assert categories_in(entries, splits=["train"]) == [
        "0001_man",
        "0002_dog",
        "0003_tree",
    ]


def test_labels_are_contiguous_and_follow_the_published_order():
    """Labels are contiguous and follow the published category order."""
    from dnndatasets.vision.ecoset import category_label_mapping

    mapping = category_label_mapping(["0003_tree", "0001_man", "0002_dog"])

    assert mapping == {"0001_man": 0, "0002_dog": 1, "0003_tree": 2}


def test_selecting_fewer_categories_is_reproducible():
    """A seeded selection of fewer categories is reproducible, and
    named categories take precedence over a category count."""
    from dnndatasets.vision.ecoset import select_categories

    available = [f"{i:04d}_c{i}" for i in range(1, 51)]
    first = select_categories(available, num_categories=5, random_seed=7)
    again = select_categories(available, num_categories=5, random_seed=7)
    chosen = select_categories(
        available, categories=["0002_c2"], num_categories=3, random_seed=7
    )

    assert first == again
    assert len(first) == 5
    assert set(first) <= set(available)
    assert chosen == ["0002_c2"]


def test_an_unknown_category_is_reported(entries):
    """Selecting a category ecoset does not hold raises."""
    from dnndatasets.vision.ecoset import select_categories

    with pytest.raises(ValueError, match="0099_wyvern"):
        select_categories(["0001_man"], categories=["0099_wyvern"])


def test_files_per_category_caps_each_category(entries):
    """files_per_category caps the entries taken from each category."""
    from dnndatasets.vision.ecoset import select_entries

    chosen = select_entries(
        entries,
        splits=["train"],
        categories=["0001_man", "0002_dog"],
        files_per_category=1,
        random_seed=3,
    )

    per_category = {}
    for entry in chosen:
        category = entry.name.split("/")[1]
        per_category[category] = per_category.get(category, 0) + 1

    assert per_category == {"0001_man": 1, "0002_dog": 1}


def test_only_the_requested_splits_are_selected(entries):
    """Only entries from the requested splits are selected."""
    from dnndatasets.vision.ecoset import select_entries

    chosen = select_entries(entries, splits=["val"], categories=["0001_man"])

    assert [entry.name for entry in chosen] == [
        "val/0001_man/val_man_0001.jpg"
    ]


def test_subset_config_rejects_a_split_ecoset_does_not_publish():
    """A split ecoset does not publish is rejected by the subset
    configuration."""
    from dnndatasets.vision.ecoset import EcosetSubsetConfig

    with pytest.raises(ValueError, match="validation"):
        EcosetSubsetConfig(splits=["validation"])


def test_download_without_the_password_refuses_before_any_request(
    monkeypatch, tmp_path
):
    """The dataset info declares a password gate and where to obtain
    it, and a download without a password refuses before the archive
    is contacted, naming where the licence is accepted.
    """
    from dnndatasets.access import AccessRequirement, DatasetAccessError
    from dnndatasets.base import DownloadConfig
    from dnndatasets.vision import ecoset

    def _no_network(*args, **kwargs):
        """Fail the test if the archive is contacted."""
        raise AssertionError("the archive was contacted without a password")

    monkeypatch.setattr(ecoset, "remote_size", _no_network)
    monkeypatch.setattr(ecoset, "http_range_fetcher", _no_network)

    downloader = ecoset.EcosetDownloader(
        config=DownloadConfig(data_dir=tmp_path)
    )
    access = downloader.info.access

    assert isinstance(access, AccessRequirement)
    assert access.credential == "password"
    assert "codeocean.com" in access.obtain_url
    with pytest.raises(DatasetAccessError) as excinfo:
        downloader.download()

    assert "codeocean.com" in str(excinfo.value)


def test_the_password_is_never_written_into_the_dataset(
    fake_archive, tmp_path
):
    """Run a whole download and search everything it wrote.

    The credential is used to decrypt and must reach nothing else: not
    the events files, not dataset_description.json, not the citation
    boilerplate. The test walks the whole tree, so every file written
    is checked.
    """
    from dnndatasets.base import DownloadConfig
    from dnndatasets.vision import ecoset

    secret = "licence-password-9f3a"
    config = DownloadConfig(data_dir=tmp_path, password=secret)
    config.subset_config = ecoset.EcosetSubsetConfig(splits=["val"])
    result = ecoset.EcosetDownloader(config=config).download()

    assert fake_archive["pwd"] == secret.encode("utf-8")

    written = [
        p for p in Path(result["dataset_dir"]).rglob("*") if p.is_file()
    ]
    assert written, "the download wrote nothing"
    needle = secret.encode("utf-8")
    for path in written:
        assert (
            needle not in path.read_bytes()
        ), f"credential leaked into {path}"


@pytest.fixture
def fake_archive(monkeypatch, entries):
    """Stand in for the remote archive, so a download reads no bytes.

    The password gate is satisfied by the configuration alone, and
    every entry decrypts to a few bytes naming itself. The returned
    mapping holds the password the last read was given.
    """
    from dnndatasets.vision import ecoset

    seen = {}

    class _FakeRemoteZip:
        """A remote archive stand-in serving the fixture entries."""

        def __init__(self, fetch, size):
            """Accept the fetcher and size without contacting anything."""
            pass

        def entries(self):
            """Return the fixture's central directory entries."""
            return entries

        def read(self, entry, pwd=None):
            """Record the password and return bytes naming the entry."""
            seen["pwd"] = pwd
            return b"\xff\xd8\xff" + entry.name.encode("utf-8")

    monkeypatch.setattr(ecoset, "RemoteZip", _FakeRemoteZip)
    monkeypatch.setattr(ecoset, "remote_size", lambda *a, **k: 4096)
    monkeypatch.setattr(
        ecoset, "http_range_fetcher", lambda *a, **k: (lambda s, e: b"")
    )
    return seen


def _written_names(dataset_dir):
    """The stimulus filenames a download wrote, sorted."""
    stimuli = Path(dataset_dir) / "stimuli"
    return sorted(path.name for path in stimuli.rglob("*") if path.is_file())


def test_a_share_of_each_category_reaches_the_download(fake_archive, tmp_path):
    """A sample_fraction given to the download reaches the selection.

    ecoset declares honours_sample_fraction because it holds a
    category as a list before choosing.
    """
    from dnndatasets.base import DownloadConfig
    from dnndatasets.vision import ecoset

    config = DownloadConfig(data_dir=tmp_path, password="p")
    config.subset_config = ecoset.EcosetSubsetConfig(
        splits=["train"], sample_fraction=0.5
    )

    result = ecoset.EcosetDownloader(config=config).download()

    # 0001_man holds two train images and keeps one; the two
    # single-image categories keep their one, a share never rounding a
    # category away entirely.
    assert _written_names(result["dataset_dir"]) == [
        "bing_man_0275.jpg",
        "bing_tree_0044.jpg",
        "flickr_dog_0001.jpg",
    ]


def test_an_excluded_entry_is_not_written(fake_archive, tmp_path):
    """The exclusion reaches select_entries from the download, not
    only from a caller holding the function directly."""
    from dnndatasets.base import DownloadConfig
    from dnndatasets.vision import ecoset

    config = DownloadConfig(data_dir=tmp_path, password="p")
    config.subset_config = ecoset.EcosetSubsetConfig(
        splits=["train"],
        categories=["0001_man"],
        files_per_category=1,
        exclude_items=["train/0001_man/bing_man_0275.jpg"],
    )

    result = ecoset.EcosetDownloader(config=config).download()

    assert _written_names(result["dataset_dir"]) == ["flickr_man_0107.jpg"]
