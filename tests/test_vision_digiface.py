"""Tests for which DigiFace archives a selection fetches.

Both releases are published as a handful of large archives, each
holding a contiguous block of identities: five of 2,000 for
DigiFace-1M72 and three of about 33,000 for DigiFace-1M5. Asking for
identities means asking for whichever archives hold them, so a mistake
in that arithmetic costs gigabytes or silently returns the wrong
people.

The selection is exercised directly, since downloading either release
means tens of gigabytes.
"""

import random

import pytest

from dnndatasets.base import DownloadConfig
from dnndatasets.vision.digiface1m5 import DigiFace1M5Downloader
from dnndatasets.vision.digiface1m72 import (
    DigiFace1M72Downloader,
    DigiFace1M72SubsetConfig,
)


@pytest.fixture
def seventy_two(tmp_path):
    """A DigiFace-1M72 downloader writing into a temporary directory."""
    return DigiFace1M72Downloader(config=DownloadConfig(data_dir=tmp_path))


@pytest.fixture
def five(tmp_path):
    """A DigiFace-1M5 downloader writing into a temporary directory."""
    return DigiFace1M5Downloader(config=DownloadConfig(data_dir=tmp_path))


def test_the_identity_blocks_are_contiguous(seventy_two, five):
    """Each block starts at the identity after the previous block's
    last, so no identity sits in two blocks and a range query fetches
    only the archives holding it."""
    for downloader in (seventy_two, five):
        ranges = sorted(downloader.get_subset_ranges().values())
        for (_, earlier_end), (later_start, _) in zip(ranges, ranges[1:]):
            assert later_start == earlier_end + 1, f"{ranges} has a gap"


@pytest.mark.parametrize(
    "wanted,archives",
    [(2000, 1), (2001, 2), (20000, 5)],
)
def test_a_count_of_identities_takes_whole_archives(
    seventy_two, wanted, archives
):
    """Each archive holds 2,000, so 2,001 needs two of them, and a
    count beyond the release takes the five archives there are."""
    urls = seventy_two._get_urls_for_num_identities(
        wanted, seventy_two.get_subset_urls()
    )

    assert len(urls) == archives


def test_an_identity_range_takes_the_archives_holding_it(seventy_two):
    """An identity range fetches exactly the archives holding it:
    identity 1999 ends the first archive and 2000 starts the second,
    and the three archives holding neither are left out."""
    urls = seventy_two._get_urls_for_id_range(
        1999, 2000, seventy_two.get_subset_urls()
    )

    assert len(urls) == 2


def test_a_small_count_resolves_through_the_download_path(tmp_path):
    """A count of 2,000, one archive's worth, resolves to one published
    archive.

    ``get_download_urls`` sends a request for 2,000 or fewer identities
    to its own selector, which ``_get_urls_for_num_identities`` does not
    cover, so the request is resolved through the public method.
    """
    downloader = DigiFace1M72Downloader(
        config=DownloadConfig(
            data_dir=tmp_path,
            subset_config=DigiFace1M72SubsetConfig(
                num_identities=2000,
                files_per_category=2,
                random_seed=42,
            ),
        )
    )

    urls = downloader.get_download_urls()

    assert len(urls) == 1, "2,000 identities fit in one archive"
    assert set(urls) <= set(downloader.get_subset_urls().values())


def test_a_seeded_request_always_takes_the_same_archive(tmp_path):
    """The seed the record names decides which archive is fetched.

    A request for fewer identities than one archive holds picks one of
    the five at random, drawn from ``random_seed``, so the same
    specification fetches the same archive on every run. The ambient
    generator is disturbed before each attempt, and the configured seed
    overrides it.
    """
    chosen = set()
    for attempt in range(8):
        random.seed(attempt)
        downloader = DigiFace1M72Downloader(
            config=DownloadConfig(
                data_dir=tmp_path / f"attempt-{attempt}",
                subset_config=DigiFace1M72SubsetConfig(
                    num_identities=2,
                    files_per_category=2,
                    random_seed=42,
                ),
            )
        )
        chosen.update(downloader.get_download_urls())

    assert len(chosen) == 1, (
        f"one seed selected {len(chosen)} different archives across "
        f"runs: {sorted(chosen)}"
    )


# Subset specifications and archive member paths are parsed outside
# download(), so the parsing can be asked directly: an unreadable
# specification is the caller's mistake and raises, while a member that
# is not an identity image is an ordinary part of an archive and is
# reported by returning None.


def test_subset_numbers_reads_every_form_a_caller_may_give():
    """Subset numbers are read from names, strings and integers, and
    an unreadable subset specification raises ValueError naming it."""
    from dnndatasets.vision.digiface_base import subset_numbers

    assert subset_numbers(["subset_3", "1", 2]) == [1, 2, 3]
    with pytest.raises(ValueError, match="banana"):
        subset_numbers(["1", "banana"])


def test_an_identity_member_is_read_for_digiface1m5():
    """A DigiFace-1M5 member path yields its identity and file name,
    and a member that is not an identity image yields None."""
    from dnndatasets.vision.digiface1m5 import identity_from_member

    assert identity_from_member("100000/0.png") == (100000, "0.png")
    assert identity_from_member("README.txt") is None
    assert identity_from_member("notanid/0.png") is None


def test_the_three_published_layouts_are_read_for_digiface1m72():
    """All three DigiFace-1M72 member layouts yield the same identity,
    and an ``id_`` folder with a non-numeric suffix yields None."""
    from dnndatasets.vision.digiface1m72 import identity_from_member

    for member in (
        "part_1/id_000001/00.jpg",
        "id_000001/00.jpg",
        "000001/00.jpg",
    ):
        assert identity_from_member(member) == ("id_000001", 1, "00.jpg")
    assert identity_from_member("id_abc/00.jpg") is None


def test_an_identity_directory_name_is_read_or_reported():
    """An identity directory name yields its number, or None."""
    from dnndatasets.vision.digiface1m72 import identity_from_directory_name

    assert identity_from_directory_name("id_00001") == 1
    assert identity_from_directory_name("42") == 42
    assert identity_from_directory_name("id_abc") is None
    assert identity_from_directory_name("metadata") is None
