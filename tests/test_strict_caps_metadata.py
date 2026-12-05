"""Counts outside what a source holds, and metadata a source never gave.

A request for more categories, items or identities than a source holds
raises, as does a count of zero or below and an empty explicit list.
A keyword naming DigiFace subsets selects those subsets, and a terse
``subset_spec`` given beside another selection is either honoured
with it or refused. The citation material and the dataset record
carry only what the dataset declares: a missing citation raises
naming the field, and a missing optional field is left out.
"""

import json

import pytest

from dnndatasets.audition.esc50 import Esc50SubsetConfig
from dnndatasets.audition.esc50 import _select_categories as esc50_select
from dnndatasets.audition.vggsound import (
    VggsoundSubsetConfig,
    _selected_categories,
)
from dnndatasets.base import DatasetInfo, DownloadConfig
from dnndatasets.bids import create_dataset_description
from dnndatasets.citations import references
from dnndatasets.citations.auto_save import create_citation_files
from dnndatasets.citations.dataset_boilerplate import (
    BoilerplateConfig,
    BoilerplateMixin,
    DatasetBoilerplateGenerator,
    generate_boilerplate_from_download,
)
from dnndatasets.quotas import split_shares
from dnndatasets.selection import seeded_positions
from dnndatasets.vision.digiface1m5 import (
    DigiFace1M5Downloader,
    DigiFace1M5SubsetConfig,
)
from dnndatasets.vision.digiface1m72 import (
    DigiFace1M72Downloader,
    DigiFace1M72SubsetConfig,
)
from dnndatasets.vision.ecoset import select_categories
from dnndatasets.vision.things import ThingsDownloader, ThingsSubsetConfig

ESC50_CATEGORIES = ["dog", "rain", "siren"]
ECOSET_CATEGORIES = ["0001_man", "0002_dog", "0003_cat"]

DIGIFACE5_SUBSET_2 = set(range(133333, 166666))
DIGIFACE72_SUBSET_3 = set(range(4000, 6000))


def _esc50_rows():
    """Two ESC-50 rows per category, as the selection reads them."""
    return [{"category": name} for name in ESC50_CATEGORIES * 2]


def _digiface_downloader(release, **fields):
    """A quiet DigiFace downloader for the given subset fields."""
    classes = {
        "1m5": (DigiFace1M5Downloader, DigiFace1M5SubsetConfig),
        "1m72": (DigiFace1M72Downloader, DigiFace1M72SubsetConfig),
    }
    downloader_class, config_class = classes[release]
    return downloader_class(
        config=DownloadConfig(
            subset_config=config_class(**fields), verbose=False
        )
    )


def _archive_names(downloader):
    """The archive file names a downloader would fetch."""
    return [url.rsplit("/", 1)[-1] for url in downloader.get_download_urls()]


def _cited_info(**overrides):
    """Dataset metadata with a citation, as a generator receives it."""
    info = {
        "name": "uncited",
        "description": "A set.",
        "citation": "Someone, A. (1999). A set. A venue.",
        "homepage": None,
        "license": None,
        "version": None,
    }
    info.update(overrides)
    return info


def _write_record(directory, drop=()):
    """Write a dataset record, leaving out the keys named in ``drop``."""
    record = {
        "Name": "food101",
        "Description": "101 food categories.",
        "HowToAcknowledge": "Bossard et al. ECCV 2014",
        "ReferencesAndLinks": [
            "https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/"
        ],
        "GeneratedBy": [
            {
                "Name": "dnndatasets",
                "Configuration": {"num_categories": 5, "random_seed": 3},
            }
        ],
    }
    for key in drop:
        record.pop(key)
    directory.mkdir()
    (directory / "dataset_description.json").write_text(json.dumps(record))
    return directory


class _CitedSource(BoilerplateMixin):
    """A boilerplate source whose metadata declares a citation."""

    def __init__(self):
        """Keep a download configuration without a subset."""
        self.config = DownloadConfig(verbose=False)

    @property
    def info(self) -> DatasetInfo:
        """Return Food-101 metadata with its declared citation."""
        return DatasetInfo(
            name="food101",
            description="101 food categories.",
            citation="Bossard et al. ECCV 2014",
            homepage="https://data.vision.ee.ethz.ch/",
            version="1.0",
        )


# Category counts outside what the source holds.


def test_an_esc50_category_count_outside_the_source_is_refused():
    """ESC-50 raises for a count of categories below one."""
    with pytest.raises(ValueError, match="num_categories"):
        esc50_select(_esc50_rows(), Esc50SubsetConfig(num_categories=0))


def test_an_empty_vggsound_category_list_is_refused():
    """An explicit empty list of VGGSound categories raises; it does
    not select every category."""
    with pytest.raises(ValueError, match="categories"):
        _selected_categories(VggsoundSubsetConfig(categories=[]))


def test_an_empty_ecoset_category_list_is_refused():
    """An explicit empty list of ecoset categories raises; it does not
    select every category."""
    with pytest.raises(ValueError, match="categories"):
        select_categories(ECOSET_CATEGORIES, categories=[])


# Item counts a class cannot meet.


def test_a_class_holding_fewer_items_than_the_quota_is_refused():
    """A seeded draw raises, naming the class, when the class holds
    fewer items than its quota."""
    positions = {"plenty": [0, 1, 2, 3], "short_class": [4]}

    with pytest.raises(ValueError, match="short_class"):
        seeded_positions(positions, 2, seed=0)


def test_no_quota_takes_every_item_of_every_class():
    """A quota of None takes every item each class holds."""
    positions = {"plenty": [0, 1, 2, 3], "short_class": [4]}

    assert seeded_positions(positions, None, seed=0) == positions


def test_a_per_category_budget_below_one_is_refused():
    """A ``files_per_category`` below one raises; zero does not mean
    an unlimited budget."""
    with pytest.raises(ValueError, match="files_per_category"):
        split_shares(0, ["train", "test"])


# DigiFace counts and modes given explicitly.


def test_a_digiface_identity_count_below_one_is_refused():
    """A DigiFace identity count of zero or below raises; it does not
    become the default selection. Both releases refuse it in the
    shared DigiFace subset configuration."""
    with pytest.raises(ValueError, match="num_identities"):
        downloader = _digiface_downloader("1m5", num_identities=0)
        downloader.get_download_urls()


def test_an_unknown_digiface72_subset_selection_mode_is_refused():
    """The DigiFace-1M72 subset configuration's ``selection_mode``
    accepts only ``sequential`` and ``random``."""
    with pytest.raises(ValueError, match="selection_mode"):
        _digiface_downloader(
            "1m72", num_identities=5, random_seed=11, selection_mode="banana"
        ).get_download_urls()


def test_an_unset_digiface72_subset_selection_mode_reads_as_random():
    """A ``selection_mode`` of None keeps the documented default,
    ``random``."""
    unset = _digiface_downloader(
        "1m72", num_identities=5, random_seed=11, selection_mode=None
    )
    default = _digiface_downloader(
        "1m72", num_identities=5, random_seed=11, selection_mode="random"
    )

    assert _archive_names(unset) == _archive_names(default)


def test_an_empty_things_edition_is_refused():
    """A THINGS edition emptied after the configuration was built
    raises; it does not become the CC0 edition."""
    subset_config = ThingsSubsetConfig()
    subset_config.edition = ""

    with pytest.raises(ValueError, match="edition"):
        ThingsDownloader(
            config=DownloadConfig(subset_config=subset_config, verbose=False)
        ).edition


# DigiFace terse specifications.


def test_a_digiface5_subset_spec_list_names_subsets():
    """A list of integers given as ``subset_spec`` names DigiFace-1M5
    subsets, and selects all of their identities."""
    downloader = DigiFace1M5Downloader(
        subset_spec=[1, 2], config=DownloadConfig(verbose=False)
    )

    selected = downloader._select_target_identities(
        downloader.config.subset_config
    )

    assert selected == set(range(100000, 166666))


def test_an_integer_subsets_keyword_names_one_subset():
    """An integer passed as the subsets keyword names that subset; it
    is not a count of identities."""
    downloader = DigiFace1M72Downloader(
        config=DownloadConfig(verbose=False), digiface72_subsets=3
    )

    selected = downloader._select_target_identities(
        downloader.config.subset_config
    )

    assert selected == DIGIFACE72_SUBSET_3


def test_a_digiface5_count_spec_beside_named_subsets_is_honoured():
    """A count given as ``subset_spec`` beside named DigiFace-1M5
    subsets is drawn from those subsets alone."""
    downloader = DigiFace1M5Downloader(
        subset_spec=40000,
        digiface5_subsets=["1", "3"],
        config=DownloadConfig(verbose=False),
    )

    selected = downloader._select_target_identities(
        downloader.config.subset_config
    )

    assert len(selected) == 40000
    assert not selected & DIGIFACE5_SUBSET_2


def test_two_subset_lists_are_refused():
    """Subsets named both by ``subset_spec`` and by the subsets
    keyword raise, naming ``subset_spec``."""
    with pytest.raises(ValueError, match="subset_spec"):
        DigiFace1M72Downloader(
            subset_spec=[1],
            config=DownloadConfig(verbose=False),
            digiface72_subsets=[2],
        )


def test_a_terse_selection_beside_a_subset_config_is_refused():
    """A ``subset_spec`` or subsets keyword given with a configuration
    that already carries a subset configuration raises, naming the
    keyword."""
    config = DownloadConfig(
        subset_config=DigiFace1M72SubsetConfig(files_per_category=5),
        verbose=False,
    )

    with pytest.raises(ValueError, match="subset_spec"):
        DigiFace1M72Downloader(config=config, subset_spec=500)


def test_a_shared_download_config_keeps_each_downloader_selection():
    """Two downloaders built from one configuration keep the subsets
    each was given, and the shared configuration is left unchanged."""
    shared = DownloadConfig(verbose=False)
    first = DigiFace1M72Downloader(digiface72_subsets=[1, 2], config=shared)
    DigiFace1M72Downloader(digiface72_subsets=[3, 4], config=shared)

    assert _archive_names(first) == [
        "subjects_0-1999_72_imgs.zip",
        "subjects_2000-3999_72_imgs.zip",
    ]
    assert shared.subset_config is None


# Citation material carries only declared metadata.


def test_a_generator_without_a_citation_is_refused():
    """A boilerplate generator raises, naming the citation, when the
    dataset declares none."""
    with pytest.raises(ValueError, match="citation"):
        DatasetBoilerplateGenerator("uncited", None)


def test_a_missing_description_is_left_out_of_the_text():
    """A dataset declaring no description gets no description line."""
    generator = DatasetBoilerplateGenerator(
        "uncited", _cited_info(description=None)
    )

    text = generator.generate(BoilerplateConfig(dataset_name="uncited"))

    assert "The uncited dataset" not in text
    assert "None" not in text


def test_a_missing_homepage_is_left_out_of_every_citation_file(tmp_path):
    """No citation file names a homepage the dataset does not
    declare."""
    files = create_citation_files(
        tmp_path,
        BoilerplateConfig(dataset_name="uncited"),
        "uncited",
        _cited_info(),
    )

    for kind in ("text", "latex", "bibtex"):
        assert "example.com" not in files[kind].read_text(), kind


def test_a_bibtex_entry_needs_a_citation():
    """A free-text BibTeX entry raises, naming the citation, when the
    citation is empty."""
    with pytest.raises(ValueError, match="citation"):
        references.bibtex_from_citation("zzz", "  ")


def test_the_mixin_cites_what_the_dataset_declares():
    """The paragraph a downloader generates carries the citation its
    metadata declares."""
    text = _CitedSource().generate_boilerplate()

    assert "Bossard et al. ECCV 2014" in text
    assert "food101 citation" not in text


def test_a_record_missing_a_required_field_is_refused(tmp_path):
    """Rebuilding the paragraph from a record raises, naming the
    field, when the record lacks its name."""
    dataset_dir = _write_record(tmp_path / "ds-food101", drop=["Name"])

    with pytest.raises(ValueError, match="Name"):
        generate_boilerplate_from_download(dataset_dir)


def test_a_record_without_links_names_no_homepage(tmp_path):
    """A paragraph rebuilt from a record without links names no
    homepage in any format."""
    dataset_dir = _write_record(
        tmp_path / "ds-food101", drop=["ReferencesAndLinks"]
    )

    rendered = generate_boilerplate_from_download(
        dataset_dir, output_format="json"
    )

    assert "example.com" not in rendered


# The dataset record carries only declared metadata.


def test_a_description_without_authors_names_none():
    """A record built without authors carries no Authors field."""
    record = create_dataset_description(
        name="uncited",
        description="A set.",
        license="CC0",
        authors=None,
    )

    assert "Authors" not in record


def test_a_description_without_a_licence_names_none():
    """A record built without a licence carries no License field."""
    record = create_dataset_description(name="uncited", description="A set.")

    assert "License" not in record
