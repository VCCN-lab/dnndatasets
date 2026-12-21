"""Selections from DigiFace and THINGS that are exact or refused.

A count alone takes identities that exist in the release, and a count
larger than the release raises. A subset that is not published raises,
and a download that cannot be met raises before any archive is chosen
or fetched and before a dataset directory is created, and a
DigiFace-1M72 configuration keeps the subsets the caller named. The
DigiFace-1M5 range table matches the identities each published
archive holds. A seeded draw gives the same identities on every run
and leaves the global ``random`` state as it found it, and the
identities drawn to replace held-out ones follow the same seed. An
identity contributes at most ``files_per_category`` events rows. A
THINGS download takes a count of concepts, and the directory names
the edition, the concepts and the images taken per concept. The
configuration helper prints nothing.
"""

import json
import random
import re
import zipfile
from pathlib import Path

import pytest

from dnndatasets import utils
from dnndatasets.base import DownloadConfig
from dnndatasets.vision import digiface1m72, things
from dnndatasets.vision.digiface1m5 import (
    DigiFace1M5Downloader,
    DigiFace1M5SubsetConfig,
)
from dnndatasets.vision.digiface1m72 import (
    DigiFace1M72Downloader,
    DigiFace1M72SubsetConfig,
    get_digiface1m72_config,
)
from dnndatasets.vision.things import (
    CC0_PREFIX,
    ThingsDownloader,
    ThingsSubsetConfig,
)

_CONCEPTS = ["acorn", "airbag", "banana", "zucchini"]


@pytest.fixture
def five():
    """A quiet DigiFace-1M5 downloader in sequential mode."""
    return DigiFace1M5Downloader(config=DownloadConfig(verbose=False))


@pytest.fixture
def seventy_two():
    """A quiet DigiFace-1M72 downloader in sequential mode."""
    return DigiFace1M72Downloader(config=DownloadConfig(verbose=False))


@pytest.fixture
def archive(tmp_path):
    """A DigiFace-1M72 archive holding three images of identity 0."""
    path = tmp_path / "subjects_0-1999_72_imgs.zip"
    with zipfile.ZipFile(path, "w") as zf:
        for index in range(3):
            zf.writestr(f"id_000000/{index:02d}.jpg", b"image")
    return path


class _Entry:
    """A zip entry, as far as the THINGS selection reads one."""

    def __init__(self, name):
        """Hold the entry's name; no entry here is a directory."""
        self.name = name
        self.is_dir = False


@pytest.fixture
def things_archive(monkeypatch):
    """Stand in for the CC0 archive, holding one image of four concepts.

    The archive is never contacted: every entry reads as a few bytes
    naming itself.
    """

    class _FakeRemoteZip:
        """A remote archive stand-in serving the fixture entries."""

        def __init__(self, fetch, size):
            """Accept the fetcher and size without contacting anything."""

        def entries(self):
            """Return one CC0 image entry per concept."""
            return [
                _Entry(f"{CC0_PREFIX}/{concept}.jpg") for concept in _CONCEPTS
            ]

        def read(self, entry, pwd=None):
            """Return bytes naming the entry."""
            return b"\xff\xd8\xff" + entry.name.encode("utf-8")

    monkeypatch.setattr(things, "RemoteZip", _FakeRemoteZip)
    monkeypatch.setattr(things, "remote_size", lambda *a, **k: 4096)
    monkeypatch.setattr(
        things, "http_range_fetcher", lambda *a, **k: (lambda s, e: b"")
    )


def _seventy_two_for(tmp_path, **fields):
    """A quiet, seeded DigiFace-1M72 downloader for the given fields."""
    subset_config = DigiFace1M72SubsetConfig(random_seed=11)
    for name, value in fields.items():
        setattr(subset_config, name, value)
    return DigiFace1M72Downloader(
        config=DownloadConfig(
            data_dir=str(tmp_path / "data"),
            cache_dir=str(tmp_path / "cache"),
            subset_config=subset_config,
            verbose=False,
        )
    )


# An unknown subset, for DigiFace-1M72.


def test_an_unknown_subset_beside_a_count_is_refused(seventy_two):
    """A count drawn from an unpublished subset raises, naming it."""
    config = DigiFace1M72SubsetConfig(
        digiface72_subsets=[6], num_identities=5, random_seed=3
    )

    with pytest.raises(ValueError, match=r"\b6\b"):
        seventy_two._select_target_identities(config)


# A count larger than the release, and refused downloads.


def test_a_digiface72_count_alone_beyond_the_release_is_refused(
    seventy_two,
):
    """DigiFace-1M72 holds 10,000 identities, so a count alone of one
    more raises and names the count."""
    config = DigiFace1M72SubsetConfig(num_identities=10001)

    with pytest.raises(ValueError, match="10001"):
        seventy_two._select_target_identities(config)


def test_a_refused_download_fetches_nothing_and_keeps_the_subsets(
    tmp_path, monkeypatch
):
    """A download naming an unpublished subset raises, naming it,
    without fetching an archive, and its configuration still names the
    subsets the caller gave."""
    subsets = [1, 6]
    fetched = []

    def _fetch(url, path, *args, **kwargs):
        """Record the URL and report that nothing was written."""
        fetched.append(url)
        return False

    monkeypatch.setattr(digiface1m72, "download_file_with_progress", _fetch)
    downloader = _seventy_two_for(
        tmp_path, digiface72_subsets=list(subsets), num_identities=2500
    )

    with pytest.raises(ValueError, match=r"\b6\b"):
        downloader.download()

    assert fetched == []
    assert downloader.config.subset_config.digiface72_subsets == subsets


def test_a_refused_digiface72_download_leaves_no_dataset_directory(
    tmp_path,
):
    """A DigiFace-1M72 count beyond the release raises before a dataset
    directory is created under the data directory."""
    downloader = _seventy_two_for(tmp_path, num_identities=10001)

    with pytest.raises(ValueError, match="10001"):
        downloader.download()

    assert sorted((tmp_path / "data").glob("ds-*")) == []


# DigiFace-1M5: the range table and the published archives.


def test_the_digiface5_ranges_match_the_published_archives(five):
    """Each archive is named for the first and last identity it holds,
    and the range table states the same two identities."""
    for number, url in five.get_subset_urls().items():
        first, last = re.search(r"subjects_(\d+)-(\d+)_", url).groups()

        assert five.get_subset_ranges()[number] == (
            int(first),
            int(last),
        ), f"subset {number}"


def test_a_digiface5_count_alone_of_the_whole_release(five):
    """The three archives hold 99,999 identities: a count alone of
    99,999 takes all of them, and a count of 100,000 raises."""
    start = five.get_subset_ranges()[1][0]

    everything = five._select_target_identities(
        DigiFace1M5SubsetConfig(num_identities=99999)
    )

    assert everything == set(range(start, start + 99999))
    with pytest.raises(ValueError, match="100000"):
        five._select_target_identities(
            DigiFace1M5SubsetConfig(num_identities=100000)
        )


# DigiFace-1M5: the archives a request fetches.


def _five_for(tmp_path, **fields):
    """A quiet DigiFace-1M5 downloader for the given subset fields."""
    return DigiFace1M5Downloader(
        config=DownloadConfig(
            data_dir=str(tmp_path / "data"),
            cache_dir=str(tmp_path / "cache"),
            subset_config=DigiFace1M5SubsetConfig(**fields),
            verbose=False,
        )
    )


_FIVE_REFUSALS = [
    pytest.param({"num_identities": 100000}, "100000", id="beyond-release"),
    pytest.param(
        {"num_identities": 5, "digiface5_subsets": ["4"]},
        r"\b4\b",
        id="unpublished-subset",
    ),
]


@pytest.mark.parametrize("fields, match", _FIVE_REFUSALS)
def test_a_refused_digiface5_download_fetches_nothing(
    tmp_path, monkeypatch, fields, match
):
    """A download that cannot be met raises without fetching an
    archive and before a dataset directory is created under the data
    directory."""
    fetched = []

    def _fetch(url, path, *args, **kwargs):
        """Record the URL and report that nothing was written."""
        fetched.append(url)
        return False

    monkeypatch.setattr(utils, "download_file_with_progress", _fetch)
    downloader = _five_for(tmp_path, **fields)

    with pytest.raises(ValueError, match=match):
        downloader.download()

    assert fetched == []
    assert sorted((tmp_path / "data").glob("ds-*")) == []


def test_a_digiface5_count_of_the_whole_release_takes_every_archive(
    tmp_path,
):
    """A count alone of 99,999 is the whole release, so every
    published archive is chosen."""
    downloader = _five_for(tmp_path, num_identities=99999)

    assert sorted(downloader.get_download_urls()) == sorted(
        downloader.get_subset_urls().values()
    )


# Seeded draws.


def _digiface5_draw(five):
    """Draw seven identities from DigiFace-1M5 subsets 1 and 3."""
    five.selection_mode = "random"
    return five._select_target_identities(
        DigiFace1M5SubsetConfig(
            digiface5_subsets=["1", "3"], num_identities=7, random_seed=42
        )
    )


def _digiface72_draw(seventy_two):
    """Draw ten identities from DigiFace-1M72 subsets 1 and 2."""
    seventy_two.selection_mode = "random"
    return seventy_two._select_target_identities(
        DigiFace1M72SubsetConfig(
            digiface72_subsets=[1, 2], num_identities=10, random_seed=7
        )
    )


def _digiface72_replacement(seventy_two):
    """Draw five identities with two held out and replaced."""
    seventy_two.selection_mode = "random"
    config = DigiFace1M72SubsetConfig(num_identities=5, random_seed=5)
    config._exclude_identity_ids = [1, 3]
    return seventy_two._select_target_identities(config)


def test_a_seeded_digiface5_draw_gives_the_recorded_identities(five):
    """Seed 42 draws these seven identities from subsets 1 and 3."""
    assert sorted(_digiface5_draw(five)) == [
        103278,
        113434,
        114592,
        118289,
        129256,
        132098,
        169381,
    ]


@pytest.mark.parametrize(
    "draw",
    [_digiface5_draw, _digiface72_draw, _digiface72_replacement],
    ids=["digiface1m5", "digiface1m72", "digiface1m72-replacement"],
)
def test_a_seeded_draw_leaves_the_global_random_state(five, seventy_two, draw):
    """The global ``random`` state after a seeded draw is the state
    before it."""
    downloader = five if draw is _digiface5_draw else seventy_two
    random.seed(2026)
    before = random.getstate()

    draw(downloader)

    assert random.getstate() == before


def test_replacements_follow_the_seed(seventy_two):
    """Identities drawn to replace held-out ones are the same on every
    run with one seed, whatever the global ``random`` state is."""
    fields = {"num_identities": 10, "digiface72_subsets": [1, 2]}
    excluded = list(range(2000))
    seventy_two.selection_mode = "random"
    config = DigiFace1M72SubsetConfig(random_seed=5, **fields)
    config._exclude_identity_ids = excluded

    random.seed(1)
    first = seventy_two._select_target_identities(config)
    random.seed(2)
    second = seventy_two._select_target_identities(config)

    assert first == second
    assert len(first) == fields["num_identities"]
    assert not first & set(excluded)


# Events rows per identity, for DigiFace-1M72.


@pytest.mark.parametrize(
    "on_disk",
    [[], ["00.jpg", "01.jpg", "02.jpg"]],
    ids=["none", "all"],
)
def test_an_identity_records_at_most_files_per_category_rows(
    seventy_two, archive, tmp_path, on_disk
):
    """Two images per identity give two events rows, whichever of the
    archive's images are already in the stimuli directory, and each row
    names an image on disk."""
    stimuli_dir = tmp_path / "stimuli"
    (stimuli_dir / "id_000000").mkdir(parents=True)
    for name in on_disk:
        (stimuli_dir / "id_000000" / name).write_bytes(b"image")
    config = DigiFace1M72SubsetConfig(
        digiface72_subsets=[1],
        num_identities=1,
        files_per_category=2,
        selection_mode="sequential",
    )

    _, rows, _ = seventy_two._extract_selected([archive], config, stimuli_dir)

    assert len(rows) == 2
    for row in rows:
        assert (tmp_path / row["stim_file"]).is_file()


# THINGS directory names.


def _things(tmp_path, **fields):
    """A quiet THINGS downloader for the given subset fields."""
    return ThingsDownloader(
        config=DownloadConfig(
            data_dir=str(tmp_path),
            subset_config=ThingsSubsetConfig(**fields),
            verbose=False,
        )
    )


def _things_dir(tmp_path, **fields):
    """The directory a THINGS selection is written to."""
    return _things(tmp_path, **fields).get_dataset_dir()


@pytest.mark.parametrize(
    "fields, name",
    [
        pytest.param({}, "ds-things_edition-cc0", id="cc0"),
        pytest.param(
            {
                "edition": "full",
                "categories": ["aardvark", "banana"],
                "files_per_category": 3,
            },
            "ds-things_edition-full_cat-aardvark+banana_fpc-3",
            id="full-cat-fpc",
        ),
    ],
)
def test_a_things_directory_names_the_edition_and_count(
    tmp_path, fields, name, readable_name
):
    """The directory name carries ``edition-`` first, then the concepts
    and ``fpc-`` for the images taken per concept."""
    written = _things_dir(tmp_path, **fields)

    assert written.parent == tmp_path
    assert readable_name(written) == name


# THINGS: a count of concepts.


def test_a_things_download_takes_a_count_of_concepts(
    things_archive, tmp_path, readable_name
):
    """A count of two takes the first two concepts the archive holds,
    one image each, and the directory names the edition and the
    count."""
    result = _things(tmp_path, num_categories=2).download()

    stimuli = Path(result["dataset_dir"]) / "stimuli"
    assert result["concepts"] == 2
    assert result["images"] == 2
    assert readable_name(Path(result["dataset_dir"])) == (
        "ds-things_edition-cc0_cat-2"
    )
    assert sorted(p.name for p in stimuli.iterdir()) == ["acorn", "airbag"]


def test_a_cc0_things_set_names_its_licence_by_identifier(
    things_archive, tmp_path
):
    """The CC0 edition's set names its licence ``CC0-1.0``, without a
    BIDSVersion."""
    result = _things(tmp_path, num_categories=2).download()

    description = json.loads(
        (Path(result["dataset_dir"]) / "dataset_description.json").read_text()
    )
    assert description["License"] == "CC0-1.0"
    assert "BIDSVersion" not in description


def test_a_things_count_beyond_the_archive_is_refused(
    things_archive, tmp_path
):
    """The archive holds four concepts, so a count of five raises and
    names the count."""
    downloader = _things(tmp_path, num_categories=5)

    with pytest.raises(ValueError, match="5"):
        downloader.download()


def test_a_things_directory_names_the_count_after_the_edition(
    tmp_path, readable_name
):
    """``cat-`` carries the count, between ``edition-`` and ``fpc-``."""
    downloader = _things(
        tmp_path, edition="full", num_categories=5, files_per_category=3
    )

    assert readable_name(downloader.get_dataset_dir()) == (
        "ds-things_edition-full_cat-5_fpc-3"
    )


# The configuration helper reports through warnings, not stdout.


def test_the_config_helper_prints_nothing(tmp_path, capsys):
    """Reading the identities of a dataset to exclude prints nothing,
    and the identities found are attached to the configuration."""
    existing = tmp_path / "existing"
    (existing / "stimuli" / "id_000001").mkdir(parents=True)

    config = get_digiface1m72_config(exclude_existing_dataset=str(existing))

    assert capsys.readouterr().out == ""
    assert config.subset_config._exclude_identity_ids == [1]


def test_an_exclusion_holding_no_identities_warns(tmp_path, capsys):
    """A dataset to exclude that holds no identities gives a warning
    naming it and prints nothing."""
    existing = tmp_path / "existing"
    (existing / "stimuli").mkdir(parents=True)

    with pytest.warns(UserWarning, match="existing"):
        get_digiface1m72_config(exclude_existing_dataset=str(existing))

    assert capsys.readouterr().out == ""
