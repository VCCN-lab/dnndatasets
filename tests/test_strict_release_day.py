"""Names a set carries before it is downloaded, and the ``frac-`` part.

A DigiFace-1M72 request naming no archive, or naming more archives than
its identities need, has its archives chosen from the selection, and
the directory written names the archives chosen. The directory given
before a download is the one the download writes, a second downloader
built from the same request finds that set, choosing the archives for
the name fetches nothing, and asking for the name first leaves the
identities drawn as they are when nobody asks. A downloader chooses
once: without a seed its name, its archives and its download agree,
and a verbose downloader reports its choice once.

A sample fraction is named in whole percent, read off the fraction
without float error. A fraction that is not a whole percent is refused,
naming the fraction, before anything is fetched.
"""

import re
import zipfile
from pathlib import Path

import pytest

from dnndatasets import api, utils
from dnndatasets.audition import audioset, fsd50k, natural_sounds_165
from dnndatasets.audition import vggsound
from dnndatasets.audition.audioset import (
    AudioSetDownloader,
    AudioSetSubsetConfig,
)
from dnndatasets.base import DownloadConfig
from dnndatasets.naming import fraction_entity
from dnndatasets.vision import digiface1m72
from dnndatasets.vision.digiface1m72 import (
    DigiFace1M72Downloader,
    DigiFace1M72SubsetConfig,
    get_digiface1m72_config,
)

#: Every module holding the download helper under its own name.
_HOLDERS = (
    api,
    utils,
    digiface1m72,
    audioset,
    fsd50k,
    natural_sounds_165,
    vggsound,
)

#: A DigiFace-1M72 archive, named for the first and last identity held.
_ARCHIVE = re.compile(r"subjects_(\d+)-(\d+)_72_imgs\.zip$")


def _write_archive(url, path, per_archive):
    """Write a stand-in for the archive ``url`` names at ``path``.

    It holds one image of each of the first ``per_archive`` identities
    the archive's name gives, or of every one when ``per_archive`` is
    None.
    """
    first, last = (int(n) for n in _ARCHIVE.search(url).groups())
    stop = last + 1 if per_archive is None else first + per_archive
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        for identity in range(first, stop):
            zf.writestr(f"id_{identity:06d}/00.png", b"image")


def _stub_fetch(monkeypatch, per_archive):
    """Replace the download helper in every module holding it.

    Every URL asked for is recorded. A DigiFace-1M72 archive is
    answered with a stand-in archive; any other URL is reported as not
    written.
    """
    fetched = []

    def fetch(url, path, *args, **kwargs):
        """Record ``url``, writing a stand-in archive where one is named."""
        fetched.append(url)
        if not _ARCHIVE.search(url):
            return False
        _write_archive(url, Path(path), per_archive)
        return True

    for holder in _HOLDERS:
        monkeypatch.setattr(holder, "download_file_with_progress", fetch)
    return fetched


@pytest.fixture
def fetched(monkeypatch):
    """The URLs asked for; each archive holds its first identity."""
    return _stub_fetch(monkeypatch, per_archive=1)


@pytest.fixture
def fetched_whole(monkeypatch):
    """The URLs asked for; each archive holds all its identities."""
    return _stub_fetch(monkeypatch, per_archive=None)


# DigiFace-1M72: the directory named before a download.


def _held_out(root):
    """A DigiFace set under ``root`` holding identities 0 to 4."""
    for identity in range(5):
        stimuli = root / "held" / "stimuli" / f"id_{identity:06d}"
        stimuli.mkdir(parents=True, exist_ok=True)
    return str(root / "held")


def _request(root, kind, fields):
    """The download configuration a request names, writing under ``root``.

    ``kind`` is ``"helper"`` for :func:`get_digiface1m72_config` given
    ``fields``, ``"excluded"`` for the same helper also excluding the
    identities of :func:`_held_out`, and ``"subset"`` for a
    :class:`DigiFace1M72SubsetConfig` built from ``fields``.
    """
    if kind == "helper":
        config = get_digiface1m72_config(**fields)
    elif kind == "excluded":
        config = get_digiface1m72_config(
            exclude_existing_dataset=_held_out(root), **fields
        )
    else:
        config = DownloadConfig(
            subset_config=DigiFace1M72SubsetConfig(**fields)
        )
    config.data_dir = str(root / "data")
    config.cache_dir = str(root / "cache")
    config.verbose = False
    return config


def _downloader(root, kind, fields):
    """A DigiFace-1M72 downloader for the request, writing under ``root``."""
    return DigiFace1M72Downloader(config=_request(root, kind, fields))


#: Requests whose archives are chosen from the selection: counts naming
#: no archive, drawn sequentially or at random under a seed, counts
#: naming more archives than they need, and counts with identities
#: held out.
REQUESTS = [
    pytest.param("helper", {}, id="helper-default"),
    pytest.param("subset", {"num_identities": 2000}, id="count-random"),
    pytest.param(
        "subset",
        {"num_identities": 500, "random_seed": 7},
        id="count-random-seed-7",
    ),
    pytest.param(
        "subset",
        {"num_identities": 2000, "selection_mode": "sequential"},
        id="count-sequential",
    ),
    pytest.param(
        "subset", {"num_identities": 2500}, id="count-beyond-one-archive"
    ),
    pytest.param(
        "subset",
        {
            "num_identities": 100,
            "digiface72_subsets": [1, 2],
            "selection_mode": "sequential",
        },
        id="named-more-than-needed",
    ),
    pytest.param(
        "subset",
        {"num_identities": 2001, "digiface72_subsets": [2, 4]},
        id="named-random",
    ),
    pytest.param(
        "excluded",
        {"selection_mode": "sequential"},
        id="excluded-sequential",
    ),
    pytest.param("excluded", {}, id="excluded-random"),
]


@pytest.mark.parametrize("kind, fields", REQUESTS)
def test_the_name_before_download_is_the_directory_written(
    tmp_path, fetched, kind, fields
):
    """The directory a downloader names before its download is the
    directory that download writes."""
    downloader = _downloader(tmp_path, kind, fields)

    before = downloader.get_dataset_dir()
    written = Path(downloader.download()["dataset_dir"])

    assert written == before


@pytest.mark.parametrize("kind, fields", REQUESTS)
def test_a_fresh_downloader_finds_the_set_written(
    tmp_path, fetched, kind, fields
):
    """A second downloader built from the same request names the
    directory the first wrote and reports the set present, which is
    what the CLI asks before downloading."""
    first = _downloader(tmp_path, kind, fields)
    written = Path(first.download()["dataset_dir"])

    fresh = _downloader(tmp_path, kind, fields)

    assert fresh.get_dataset_dir() == written
    assert fresh.is_downloaded()


@pytest.mark.parametrize("kind, fields", REQUESTS)
def test_naming_a_request_fetches_nothing(tmp_path, fetched, kind, fields):
    """Choosing the archives for the name fetches nothing, creates
    neither the cache nor the data directory, and names the request
    alike when asked twice."""
    downloader = _downloader(tmp_path, kind, fields)

    first = downloader.get_dataset_dir()
    second = downloader.get_dataset_dir()

    assert fetched == []
    assert first == second
    assert not (tmp_path / "data").exists()
    assert not (tmp_path / "cache").exists()


def _written_identities(dataset_dir):
    """The identity folders a written set holds, sorted."""
    stimuli = Path(dataset_dir) / "stimuli"
    return sorted(entry.name for entry in stimuli.iterdir())


#: Counts of 500 drawn from one archive the seed chooses.
DRAWS = [
    pytest.param("subset", {"num_identities": 500}, id="count-random"),
    pytest.param("excluded", {"n_ids": 500}, id="excluded-random"),
]


@pytest.mark.parametrize("kind, fields", DRAWS)
def test_naming_first_leaves_the_identities_drawn_alone(
    tmp_path, fetched_whole, kind, fields
):
    """A download whose name was asked for first writes the identities
    a download of the same request writes when nobody asked."""
    named = _downloader(tmp_path / "named", kind, fields)
    named.get_dataset_dir()
    unnamed = _downloader(tmp_path / "unnamed", kind, fields)

    with_name = _written_identities(named.download()["dataset_dir"])
    without_name = _written_identities(unnamed.download()["dataset_dir"])

    assert with_name == without_name
    assert len(with_name) == 500


# The frac- part.


@pytest.mark.parametrize(
    "fraction, expected",
    [
        (0.29, "frac-29pct"),
        (0.57, "frac-57pct"),
        (0.58, "frac-58pct"),
        (0.1, "frac-10pct"),
        (0.05, "frac-5pct"),
        (0.01, "frac-1pct"),
        (1.0, "frac-100pct"),
    ],
)
def test_a_fraction_is_named_in_whole_percent(fraction, expected):
    """A fraction is named by the whole percent it states."""
    assert fraction_entity(fraction) == expected


def _audioset(root, fraction):
    """A quiet AudioSet downloader taking ``fraction`` of each class."""
    return AudioSetDownloader(
        config=DownloadConfig(
            data_dir=str(root / "data"),
            cache_dir=str(root / "cache"),
            subset_config=AudioSetSubsetConfig(sample_fraction=fraction),
            verbose=False,
        )
    )


def test_an_audioset_set_names_its_fraction(tmp_path):
    """An AudioSet set taking 29 % of each class is named
    ``frac-29pct``."""
    name = _audioset(tmp_path, 0.29).get_dataset_dir().name

    assert "frac-29pct" in name.split("_")


@pytest.mark.parametrize("fraction", [0.005, 0.125, 0.291])
def test_a_fraction_finer_than_a_percent_is_refused(tmp_path, fraction):
    """A fraction that is not a whole percent has no name of its own,
    so it is refused, naming the fraction."""
    with pytest.raises(ValueError, match="whole percent") as refused:
        _audioset(tmp_path, fraction).get_dataset_dir()

    assert str(fraction) in str(refused.value)


def test_a_refused_fraction_fetches_nothing(tmp_path, fetched):
    """A download asking for a fraction finer than a percent raises
    before anything is fetched or a data directory is created."""
    with pytest.raises(ValueError, match="whole percent"):
        _audioset(tmp_path, 0.005).download()

    assert fetched == []
    assert not (tmp_path / "data").exists()


# DigiFace-1M72: one plan per downloader.


def test_an_unseeded_request_is_named_as_it_is_written(tmp_path, fetched):
    """Without a seed each downloader chooses its archive at random,
    and the directory it names before its download, and the archives
    it lists, are the ones its download writes and fetches."""
    for attempt in range(10):
        root = tmp_path / str(attempt)
        downloader = _downloader(
            root, "subset", {"num_identities": 500, "random_seed": None}
        )
        before = downloader.get_dataset_dir()
        urls = downloader.get_download_urls()
        fetched.clear()

        written = Path(downloader.download()["dataset_dir"])

        assert written == before
        assert fetched == urls


def test_a_verbose_downloader_reports_its_choice_once(
    tmp_path, fetched, capsys
):
    """A verbose downloader reports the archive it chose once, however
    often it is asked for its name, its archives or its download."""
    config = _request(tmp_path, "subset", {"num_identities": 500})
    config.verbose = True
    downloader = DigiFace1M72Downloader(config=config)

    downloader.get_dataset_dir()
    downloader.is_downloaded()
    downloader.get_download_urls()
    downloader.download()

    printed = capsys.readouterr().out
    assert len(re.findall("selected subset", printed)) == 1


def test_two_seeded_downloaders_plan_alike(tmp_path):
    """Two downloaders of one request under seed 42 name the same set
    and list the same archives."""
    fields = {"num_identities": 500}
    first = _downloader(tmp_path / "first", "subset", fields)
    second = _downloader(tmp_path / "second", "subset", fields)

    assert first.get_dataset_dir().name == second.get_dataset_dir().name
    assert first.get_download_urls() == second.get_download_urls()
