"""Tests which archives a DigiFace-1M72 request downloads.

Each archive is 2,000 identities and several gigabytes, so choosing
them is the difference between fetching what was asked for and
fetching the dataset. ``get_download_urls`` chooses by three
strategies.

The archives are named for the identities they hold, so the selection
can be read directly off the file names.
"""

import pytest


def urls_for(**fields):
    """The archive names a request downloads."""
    from dnndatasets.api import DownloadConfig
    from dnndatasets.vision.digiface1m72 import (
        DigiFace1M72Downloader,
        DigiFace1M72SubsetConfig,
    )

    subset_config = DigiFace1M72SubsetConfig()
    subset_config.random_seed = 11
    for name, value in fields.items():
        setattr(subset_config, name, value)
    downloader = DigiFace1M72Downloader(
        config=DownloadConfig(subset_config=subset_config, verbose=False)
    )
    return [url.rsplit("/", 1)[-1] for url in downloader.get_download_urls()]


def test_naming_subsets_fetches_those_archives():
    """Named subsets fetch exactly the archives of those subsets."""
    assert urls_for(num_identities=2001, digiface72_subsets=[2, 4]) == [
        "subjects_2000-3999_72_imgs.zip",
        "subjects_6000-7999_72_imgs.zip",
    ]


def test_a_request_with_no_subset_config_fetches_the_first_archive():
    """Without a subset config the first archive is fetched."""
    from dnndatasets.api import DownloadConfig
    from dnndatasets.vision.digiface1m72 import DigiFace1M72Downloader

    downloader = DigiFace1M72Downloader(
        config=DownloadConfig(subset_config=None, verbose=False)
    )

    assert downloader.get_download_urls() == [downloader.get_subset_urls()[1]]


def test_excluded_identities_steer_the_choice_elsewhere():
    """Held-out analysis: an archive whose identities are already in
    hand is not fetched again."""
    chosen = urls_for(
        num_identities=500, _exclude_identity_ids=list(range(1900))
    )

    assert chosen != ["subjects_0-1999_72_imgs.zip"]
    assert len(chosen) == 1


def test_a_large_request_takes_the_archives_in_order():
    """Above one archive's worth the selection runs in subset order,
    even when random mode is asked for. The mode decides which single
    archive a small request takes, not how a large one is assembled."""
    assert urls_for(num_identities=4500, selection_mode="random") == [
        "subjects_0-1999_72_imgs.zip",
        "subjects_2000-3999_72_imgs.zip",
        "subjects_4000-5999_72_imgs.zip",
    ]


# Choosing archives reports what it chose and why. That is progress,
# and `verbose` silences it: the config declares the flag and
# `BaseDatasetDownloader.log` is its only reader.


def _quiet_downloader(**fields):
    """Return a seeded DigiFace-1M72 downloader with verbose output off."""
    from dnndatasets.api import DownloadConfig
    from dnndatasets.vision.digiface1m72 import (
        DigiFace1M72Downloader,
        DigiFace1M72SubsetConfig,
    )

    subset_config = DigiFace1M72SubsetConfig()
    subset_config.random_seed = 11
    for name, value in fields.items():
        setattr(subset_config, name, value)
    return DigiFace1M72Downloader(
        config=DownloadConfig(subset_config=subset_config, verbose=False)
    )


def test_a_quiet_request_says_nothing_about_its_choice(capsys):
    """A quiet request prints nothing, whether it takes one archive or
    several."""
    for wanted in (500, 4500):
        _quiet_downloader(num_identities=wanted).get_download_urls()

    assert capsys.readouterr().out == ""


def test_a_verbose_request_reports_the_archive_it_chose(capsys):
    """A verbose request prints the subset it chose."""
    from dnndatasets.api import DownloadConfig
    from dnndatasets.vision.digiface1m72 import (
        DigiFace1M72Downloader,
        DigiFace1M72SubsetConfig,
    )

    subset_config = DigiFace1M72SubsetConfig()
    subset_config.num_identities = 500
    subset_config.random_seed = 11
    DigiFace1M72Downloader(
        config=DownloadConfig(subset_config=subset_config, verbose=True)
    ).get_download_urls()

    assert "subset" in capsys.readouterr().out


# Two outcomes that are not progress: the request cannot be met.


def _leaving_at_most(available):
    """Exclude identities until every archive has ``available`` left."""
    excluded = []
    for start in range(0, 10000, 2000):
        excluded.extend(range(start, start + 2000 - available))
    return excluded


def test_no_archive_holding_enough_is_refused():
    """The request asked for 500 and no archive has 500 to give."""
    downloader = _quiet_downloader(
        num_identities=500, _exclude_identity_ids=_leaving_at_most(400)
    )

    with pytest.raises(ValueError, match="400"):
        downloader.get_download_urls()


def test_nothing_left_to_fetch_is_refused():
    """Every identity is held out, so the request raises."""
    downloader = _quiet_downloader(
        num_identities=500, _exclude_identity_ids=list(range(10000))
    )

    with pytest.raises(ValueError, match="no identities"):
        downloader.get_download_urls()


# How many archives there are is a fact about the dataset, read from
# the published archive list.


def test_a_request_for_everything_takes_every_published_archive():
    """A request for every identity the release holds takes every
    archive in the list."""
    from dnndatasets.api import DownloadConfig
    from dnndatasets.vision.digiface1m72 import (
        DigiFace1M72Downloader,
        DigiFace1M72SubsetConfig,
    )

    subset_config = DigiFace1M72SubsetConfig()
    subset_config.num_identities = 10_000
    downloader = DigiFace1M72Downloader(
        config=DownloadConfig(subset_config=subset_config, verbose=False)
    )

    assert sorted(downloader.get_download_urls()) == sorted(
        downloader.get_subset_urls().values()
    )


def test_the_archives_considered_are_the_ones_with_ranges():
    """Every archive the ranges describe is one the selection can
    choose, and no others.

    download() reads the subset number back off each filename it
    fetched, to record in the dataset name which archives it holds.
    The mapping is derived from the URLs, so the two agree.
    """
    from dnndatasets.vision.digiface1m72 import DigiFace1M72Downloader

    downloader = DigiFace1M72Downloader()
    urls = downloader.get_subset_urls()

    mapping = downloader._subset_numbers_by_filename()

    assert sorted(downloader.get_subset_ranges()) == sorted(urls)
    assert mapping == {
        url.rsplit("/", 1)[-1]: number for number, url in urls.items()
    }
    assert len(mapping) == len(urls), "no two archives share a filename"


def test_an_identity_range_is_refused():
    """``start_id``/``end_id`` choose which archives are fetched and
    not which identities come out of them: the extraction takes
    ``num_identities`` or two thousand, so a range of 0-2 downloads
    two thousand identities while the record states a count of two.
    A range is therefore refused, with one end only as well, before
    any archive is chosen."""
    with pytest.raises(ValueError, match="num_identities"):
        urls_for(start_id=0)
