"""Tests for the THINGS object concept and image database.

THINGS ships two image sets from one OSF repository, under different
terms, and the difference matters more than the file count. The
THINGSplus set is CC0 and holds one image per concept. The THINGS set
holds 26,107 images whose copyright belongs to their owners, released
for research and education under fair use, with commercial use,
reproduction, distribution and modification not permitted without the
owners' consent.

So ``edition`` selects which, and the two are not interchangeable:
one can be redistributed and the other cannot. The gated edition is
reached only through the credential the user supplies, because the
password note on OSF makes using the password the act of agreeing to
the licence.
"""

import warnings

import pytest

from dnndatasets.access import AccessRequirement, DatasetAccessError
from dnndatasets.api import DownloadConfig
from dnndatasets.vision.things import (
    ARCHIVE_URLS,
    CC0_PREFIX,
    FULL_PREFIX,
    ThingsDownloader,
    ThingsSubsetConfig,
    concepts_in,
    parse_entry_name,
    select_entries,
)


class Entry:
    """A zip entry, as far as the selection reads one."""

    def __init__(self, name, is_dir=False):
        """Hold the entry's name and whether it is a directory."""
        self.name = name
        self.is_dir = is_dir
        self.is_encrypted = not is_dir


def cc0_entries(concepts):
    """Return the entries of a flat CC0 archive holding the concepts."""
    return [Entry(f"{CC0_PREFIX}/")] + [
        Entry(f"{CC0_PREFIX}/{concept}.jpg") for concept in concepts
    ]


def full_entries(concepts, per_concept):
    """Return the entries of a full archive with a directory per concept."""
    entries = [Entry(f"{FULL_PREFIX}/", is_dir=True)]
    for concept in concepts:
        entries.append(Entry(f"{FULL_PREFIX}/{concept}/", is_dir=True))
        entries.extend(
            Entry(f"{FULL_PREFIX}/{concept}/{concept}_{index:02d}s.jpg")
            for index in range(1, per_concept + 1)
        )
    return entries


def downloader(**fields):
    """Return a quiet THINGS downloader for the given subset fields."""
    subset_config = ThingsSubsetConfig(**fields)
    return ThingsDownloader(
        config=DownloadConfig(subset_config=subset_config, verbose=False)
    )


# The archive layouts, which differ between the editions.


@pytest.mark.parametrize(
    "name, edition, filename",
    [
        pytest.param(
            f"{CC0_PREFIX}/aardvark.jpg", "cc0", "aardvark.jpg", id="cc0-flat"
        ),
        pytest.param(
            f"{FULL_PREFIX}/aardvark/aardvark_01b.jpg",
            "full",
            "aardvark_01b.jpg",
            id="full-concept-directory",
        ),
    ],
)
def test_a_name_is_one_image_of_one_concept(name, edition, filename):
    """The CC0 archive is flat, so the concept is the file's stem; the
    full archive holds a directory per concept."""
    assert parse_entry_name(name, edition) == ("aardvark", filename)


@pytest.mark.parametrize(
    "name,edition",
    [
        (f"{FULL_PREFIX}/aardvark/", "full"),
        (f"{CC0_PREFIX}/aardvark.jpg", "full"),
    ],
)
def test_a_name_that_is_not_an_image_of_the_edition_is_not_one(name, edition):
    """A name outside the edition's layout, including an image of the
    other edition's layout, is not parsed as an image."""
    assert parse_entry_name(name, edition) is None


def test_the_concepts_come_off_the_archive():
    """The concepts are read from the archive the images come from:
    the full archive's concept directories and the CC0 archive's file
    names."""
    full = full_entries(["aardvark", "abacus", "zucchini"], 3)
    cc0 = cc0_entries(["acorn", "airbag"])

    assert concepts_in(full, "full") == ["aardvark", "abacus", "zucchini"]
    assert concepts_in(cc0, "cc0") == ["acorn", "airbag"]


# Selecting concepts and images.


def test_every_image_of_a_concept_can_be_taken():
    """Without a cap, every image of a selected concept is taken."""
    entries = full_entries(["aardvark", "abacus"], 4)

    wanted = select_entries(entries, "full", ["aardvark"], None, None, ())

    assert len(wanted) == 4
    assert all("aardvark" in entry.name for entry in wanted)


def test_a_per_concept_cap_is_honoured():
    """A per-concept cap limits the images taken from each concept."""
    entries = full_entries(["aardvark", "abacus"], 10)

    wanted = select_entries(entries, "full", ["aardvark", "abacus"], 3, 17, ())

    assert len(wanted) == 6
    for concept in ("aardvark", "abacus"):
        assert sum(concept in entry.name for entry in wanted) == 3


def test_one_seed_selects_one_set_of_images():
    """One seed selects the same images, and another seed different ones."""
    entries = full_entries(["aardvark"], 10)

    first = select_entries(entries, "full", ["aardvark"], 3, 17, ())
    second = select_entries(entries, "full", ["aardvark"], 3, 17, ())
    other = select_entries(entries, "full", ["aardvark"], 3, 18, ())

    assert [e.name for e in first] == [e.name for e in second]
    assert [e.name for e in first] != [e.name for e in other]


def test_an_excluded_image_is_not_taken_again():
    """Item-level exclusion, so a second set holds none of the first
    set's images."""
    entries = full_entries(["aardvark"], 4)
    already = {f"{FULL_PREFIX}/aardvark/aardvark_01s.jpg"}

    wanted = select_entries(entries, "full", ["aardvark"], None, 17, already)

    assert len(wanted) == 3
    assert all(entry.name not in already for entry in wanted)


def test_the_cc0_edition_holds_one_image_per_concept():
    """One image per concept is taken; asking for more raises."""
    entries = cc0_entries(["acorn", "airbag"])

    wanted = select_entries(entries, "cc0", ["acorn", "airbag"], 1, 17, ())
    assert len(wanted) == 2

    with pytest.raises(ValueError, match="files_per_category=5"):
        select_entries(entries, "cc0", ["acorn", "airbag"], 5, 17, ())


# The editions, and what each promises.


def test_an_unknown_edition_is_refused():
    """An unknown edition is refused."""
    with pytest.raises(ValueError, match="edition"):
        ThingsSubsetConfig(edition="everything")


def test_the_editions_differ_in_terms_and_source():
    """The CC0 edition, which a caller who says nothing gets, needs no
    credential and declares no gate; the full edition declares the
    agreement and names where the terms and the password are. The
    record has to say which terms the images on disk are under, and
    they are not the same terms, and the two editions download from
    different archives."""
    cc0 = downloader()
    full = downloader(edition="full")
    access = full.info.access

    assert cc0.info.access is None
    assert isinstance(access, AccessRequirement)
    assert access.credential == "password"
    assert "osf.io" in access.obtain_url
    assert "CC0" in cc0.info.license
    assert "CC0" not in full.info.license
    assert "research" in full.info.license.lower()
    assert cc0.get_download_urls() != full.get_download_urls()


def test_the_full_edition_refuses_without_the_credential():
    """Refused before the archive is contacted: using the password is
    the act of agreeing to the licence, so the package cannot supply
    it."""
    with pytest.raises(DatasetAccessError, match="agreement"):
        downloader(edition="full").download()


def test_the_full_edition_warns_that_it_may_not_be_shared():
    """The images may not be reproduced, distributed or modified
    without their owners' consent, so a set built from them must not
    go into a container, a published set or a shared archive. Said
    when the set is built, because that is when it exists. The CC0
    edition builds without a sharing warning."""
    with pytest.warns(UserWarning, match="not be redistributed"):
        downloader(edition="full").warn_about_redistribution()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        downloader().warn_about_redistribution()


@pytest.mark.parametrize(
    "edition, url",
    [
        ("cc0", "https://osf.io/download/spgz6/"),
        ("full", "https://osf.io/download/rdxy2/"),
    ],
)
def test_each_edition_reports_its_permanent_osf_archive_url(edition, url):
    assert ARCHIVE_URLS[edition] == url
    assert downloader(edition=edition).info.source_urls == (url,)
