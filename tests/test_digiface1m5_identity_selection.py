"""Tests which identities DigiFace-1M5 selects for a request.

Each published archive holds about 33,333 identities, and
``get_subset_ranges`` documents its bounds as "Inclusive, and
non-overlapping: a shared boundary identity would put it in two
archives". The selection reads that table, so the two have to agree.

The selection is exercised directly, without fetching an archive.
"""

import pytest


@pytest.fixture
def downloader():
    """A DigiFace-1M5 downloader with verbose output off."""
    from dnndatasets.api import DownloadConfig
    from dnndatasets.vision.digiface1m5 import DigiFace1M5Downloader

    return DigiFace1M5Downloader(config=DownloadConfig(verbose=False))


@pytest.fixture
def config():
    """A DigiFace-1M5 subset configuration with its defaults."""
    from dnndatasets.vision.digiface1m5 import DigiFace1M5SubsetConfig

    return DigiFace1M5SubsetConfig()


def test_selecting_a_subset_yields_exactly_the_range_it_reports(
    downloader, config
):
    """The table says inclusive, so the selection has to be inclusive.

    Stated as a relationship, so it holds for whatever the bounds
    become.
    """
    for number, (start, end) in downloader.get_subset_ranges().items():
        config.digiface5_subsets = [str(number)]

        assert downloader._select_target_identities(config) == set(
            range(start, end + 1)
        ), f"subset {number}"


def test_no_request_takes_the_whole_first_archive(downloader, config):
    """The documented default, and subset 1 holds 33,333 identities."""
    start, end = downloader.get_subset_ranges()[1]

    selected = downloader._select_target_identities(config)

    assert selected == set(range(start, end + 1))
    assert len(selected) == 33333


def test_a_sized_request_takes_exactly_that_many(downloader, config):
    """``"500_2"`` means 500 identities from subset 2.

    Its end is derived as start + size, so this range excludes its
    end, unlike the ranges read from the table.
    """
    start = downloader.get_subset_ranges()[2][0]
    config.digiface5_subsets = ["500_2"]

    selected = downloader._select_target_identities(config)

    assert selected == set(range(start, start + 500))
    assert len(selected) == 500


def test_a_count_alone_takes_the_first_identities(downloader, config):
    """A count with no subset selects the first identities, from the
    start of subset 1, and a count within one subset selects from that
    subset's start."""
    first = downloader.get_subset_ranges()[1][0]
    start = downloader.get_subset_ranges()[2][0]
    config.num_identities = 5

    alone = downloader._select_target_identities(config)
    config.num_identities = 3
    config.digiface5_subsets = ["2"]
    within = downloader._select_target_identities(config)

    assert alone == set(range(first, first + 5))
    assert within == {start, start + 1, start + 2}


def test_a_count_spanning_two_subsets_finishes_the_first(downloader, config):
    """The last identity of subset 1 is the one an exclusive range
    drops, so a request for all of it plus one reaches for it."""
    first_start, first_end = downloader.get_subset_ranges()[1]
    second_start = downloader.get_subset_ranges()[2][0]
    config.num_identities = 33334
    config.digiface5_subsets = ["1", "2"]

    selected = downloader._select_target_identities(config)

    assert first_end in selected
    assert selected == set(range(first_start, first_end + 1)) | {second_start}


def test_naming_omits_the_subset_prefix_when_all_are_selected(downloader):
    """Selecting every archive is the whole dataset, so the directory
    name says nothing about subsets.

    The full set of archives is read from ``get_subset_ranges``.
    """
    from dnndatasets.vision.digiface1m5 import DigiFace1M5SubsetConfig

    every = sorted(downloader.get_subset_ranges())
    config = DigiFace1M5SubsetConfig()
    config.digiface5_subsets = [str(number) for number in every]

    assert "subset-" not in config.to_suffix()

    config.digiface5_subsets = [str(every[0])]

    assert f"subset-{every[0]}" in config.to_suffix()


def test_an_identity_range_is_refused(config):
    """Both DigiFace sets read ``start_id``/``end_id`` only to pick
    which archives to fetch, never to bound what is extracted from
    them, so an identity range raises. The refusal is in the shared
    base, so it holds here as well as for DigiFace-1M72."""
    from dnndatasets.api import DownloadConfig
    from dnndatasets.vision.digiface1m5 import DigiFace1M5Downloader

    config.start_id = 100000
    config.end_id = 100002
    downloader = DigiFace1M5Downloader(
        config=DownloadConfig(subset_config=config, verbose=False)
    )

    with pytest.raises(ValueError, match="num_identities"):
        downloader.get_download_urls()
