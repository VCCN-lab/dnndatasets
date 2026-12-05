"""Tests which identities DigiFace-1M72 selects for a request.

The selection decides which identities a published subset contains,
which is the part of a request a reader has to be able to trust: an
experiment that reports "1000 identities, seed 42" is describing this
function. These pin what it returns for each shape of request, without
downloading an archive.
"""

import pytest


@pytest.fixture
def downloader():
    """A downloader with no download performed.

    Only the subset config is read by the selection, so nothing here
    touches the network or the disk.
    """
    from dnndatasets.vision.digiface1m72 import DigiFace1M72Downloader

    return DigiFace1M72Downloader()


@pytest.fixture
def config():
    """A default DigiFace-1M72 subset config."""
    from dnndatasets.vision.digiface1m72 import DigiFace1M72SubsetConfig

    return DigiFace1M72SubsetConfig()


def test_a_count_alone_takes_the_first_identities(downloader, config):
    """A count alone selects the identities from zero upwards."""
    config.num_identities = 5

    assert downloader._select_target_identities(config) == set(range(5))


def test_a_count_spanning_subsets_fills_each_before_the_next(
    downloader, config
):
    """A count spanning two subsets fills the first before the second,
    in sequential mode."""
    config.selection_mode = "sequential"
    config.num_identities = 2001
    config.digiface72_subsets = [1, 2]

    selected = downloader._select_target_identities(config)

    assert len(selected) == 2001
    assert 1999 in selected, "subset 1 holds identities 0-1999"
    assert selected - set(range(2000)) == {2000}


def test_no_request_takes_the_first_subset(downloader, config):
    """The documented default: 2,000 identities from subset 1."""
    assert downloader._select_target_identities(config) == set(range(2000))


def test_one_seed_selects_one_set_of_identities(downloader, config):
    """Random selection with one seed gives the same identities twice,
    seed 7 draws the ten recorded identities from subsets 1 and 2, and
    another seed gives other identities."""
    config.selection_mode = "random"
    config.num_identities = 10
    config.digiface72_subsets = [1, 2]

    config.random_seed = 7
    first = downloader._select_target_identities(config)
    second = downloader._select_target_identities(config)
    config.random_seed = 8
    eight = downloader._select_target_identities(config)

    assert first == second
    assert sorted(first) == [
        197,
        296,
        385,
        617,
        1326,
        1617,
        2194,
        2666,
        3363,
        3882,
    ]
    assert first != eight, (
        "ten identities drawn from four thousand twice over match only "
        "if the seed is not reaching the draw"
    )


def test_excluded_identities_are_dropped_and_replaced(
    downloader, config, capsys
):
    """Held-out identities are removed and the count is made up, and a
    verbose downloader prints how many identities it excluded."""
    config.num_identities = 5
    config._exclude_identity_ids = [1, 3]

    assert downloader._select_target_identities(config) == {0, 2, 4, 5, 6}
    assert "Excluded 2 overlapping identities" in capsys.readouterr().out


def test_identities_can_be_excluded_without_naming_a_count(downloader, config):
    """Held-out analysis works over a whole subset.

    Selecting a subset and excluding an existing set, the documented
    way to build a held-out pair, removes the excluded identities from
    the subset.
    """
    config.digiface72_subsets = [1]
    config._exclude_identity_ids = [5]

    selected = downloader._select_target_identities(config)

    assert 5 not in selected
    assert len(selected) == 1999


# `verbose` is documented as "default=True" on DatasetConfig and read in
# exactly one place, `BaseDatasetDownloader.log`, through which the
# selection reports its progress.


@pytest.fixture
def quiet_downloader():
    """A DigiFace-1M72 downloader with verbose output off."""
    from dnndatasets.api import DownloadConfig
    from dnndatasets.vision.digiface1m72 import DigiFace1M72Downloader

    return DigiFace1M72Downloader(config=DownloadConfig(verbose=False))


def test_a_quiet_downloader_reports_nothing_it_was_asked_to_hide(
    quiet_downloader, config, capsys
):
    """A quiet downloader prints nothing while selecting identities."""
    config.num_identities = 5
    config._exclude_identity_ids = [1, 3]

    quiet_downloader._select_target_identities(config)

    assert capsys.readouterr().out == ""


def test_a_request_that_cannot_be_met_is_refused(quiet_downloader, config):
    """Excluding more of subset 1 than it can replace from raises."""
    config.num_identities = 2000
    config.digiface72_subsets = [1]
    config._exclude_identity_ids = list(range(1500))

    with pytest.raises(ValueError, match="2000"):
        quiet_downloader._select_target_identities(config)


# The published ranges are reported by get_subset_ranges(), which the
# base class declares and each DigiFace variant answers for itself:
# 1M5's archives hold 33,333 identities each, 1M72's hold 2,000. The
# selection and the public answer read the same table.


def test_selecting_a_subset_yields_exactly_the_range_it_reports(
    downloader, config
):
    """Ties the public answer to what the selection actually does.

    Stated as a relationship, so it holds for whatever the ranges
    become: each subset yields every identity from its start to its
    end, both included.
    """
    for number, (start, end) in downloader.get_subset_ranges().items():
        config.digiface72_subsets = [number]

        assert downloader._select_target_identities(config) == set(
            range(start, end + 1)
        ), f"subset {number}"
