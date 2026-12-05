"""Tests for ImageNet-1K category selection.

``ImageNet1KSubsetConfig`` accepts category names, synsets and integer
identifiers, and the download compares each sample's integer label
against the resolved selection. An unknown name or synset is reported,
and a selection that resolves to nothing is refused, because an empty
selection disables the filter and keeps every class up to
``files_per_category``.

These exercise the resolution helpers directly; ``download()`` reaches
the network.
"""

from pathlib import Path

import pytest

from dnndatasets.base import DownloadConfig
from dnndatasets.vision.imagenet1k import (
    ImageNet1KDownloader,
    ImageNet1KSubsetConfig,
)
from dnndatasets.vision.imagenet1k_classes import (
    IMAGENET1K_SEMANTIC_CATEGORIES,
    IMAGENET1K_SYNSETS,
)

# Stand-ins for the published names: what matters is that a name maps
# to its position, not what the thousand classes are called.
NAMES = [f"category_{index:03d}" for index in range(1000)]


@pytest.fixture
def downloader(tmp_path, monkeypatch):
    """An ImageNet-1K downloader whose class names are local stand-ins."""
    instance = ImageNet1KDownloader(config=DownloadConfig(data_dir=tmp_path))
    monkeypatch.setattr(instance, "get_category_names", lambda: NAMES)
    return instance


def test_named_categories_are_resolved_to_identifiers(downloader):
    """Category names and synsets resolve to the integer identifiers of
    the categories they name, and integer categories are taken as
    identifiers unchanged."""
    named = ImageNet1KSubsetConfig(categories=["category_007", "category_042"])
    synsets = ImageNet1KSubsetConfig(categories=["n02099601", "n01440764"])
    numbered = ImageNet1KSubsetConfig(categories=[7, 42])

    assert downloader._resolve_category_selection(named) == [7, 42]
    assert downloader._resolve_category_selection(synsets) == [0, 207]
    assert downloader._resolve_category_selection(numbered) == [7, 42]


@pytest.mark.parametrize("field", ["categories", "category_names"])
def test_an_unknown_category_is_reported(downloader, field):
    """An unknown entry in categories or category_names raises and
    names it."""
    config = ImageNet1KSubsetConfig(**{field: ["golden retriever"]})

    with pytest.raises(ValueError, match="golden retriever"):
        downloader._resolve_category_selection(config)


def test_a_selection_that_resolves_to_nothing_is_refused(downloader):
    """A selection that resolves to no category is refused.

    The download skips a sample when ``selected_categories`` is
    non-empty and the label is absent from it, so an empty list
    disables the filter and keeps every class up to
    files_per_category.
    """
    config = ImageNet1KSubsetConfig(category_ids=[])

    with pytest.raises(ValueError):
        downloader._resolve_category_selection(config)


def test_the_shipped_synsets_are_well_formed_and_unique():
    """There is one synset for each of the 1000 categories, none is
    listed twice, and each is an n followed by eight digits.

    No synset is the label index written in synset form: such an id is
    well formed and unique, so only its value gives it away, and
    joining it against WordNet fails silently.
    """
    malformed = [
        synset
        for synset in IMAGENET1K_SYNSETS
        if len(synset) != 9
        or not synset.startswith("n")
        or not synset[1:].isdigit()
    ]
    placeholders = [
        synset
        for index, synset in enumerate(IMAGENET1K_SYNSETS)
        if synset == f"n{index:08d}"
    ]

    assert len(IMAGENET1K_SYNSETS) == 1000
    assert len(set(IMAGENET1K_SYNSETS)) == 1000
    assert malformed == []
    assert placeholders == []


def test_an_unknown_synset_is_reported(downloader):
    """An unknown synset raises and names the synset."""
    config = ImageNet1KSubsetConfig(categories=["n99999999"])

    with pytest.raises(ValueError, match="n99999999"):
        downloader._resolve_category_selection(config)


@pytest.mark.integration
def test_the_shipped_synsets_still_match_their_source():
    """The shipped synsets equal those in the published classes file.

    The keys are read out of the text; the fetched file is not run.
    """
    import re

    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "ILSVRC/imagenet-1k", "classes.py", repo_type="dataset"
    )
    published = re.findall(r'"(n\d{8})":', Path(path).read_text())

    assert tuple(published) == IMAGENET1K_SYNSETS


@pytest.fixture
def semantic_groups():
    """The shipped ImageNet-1K semantic groups."""
    return IMAGENET1K_SEMANTIC_CATEGORIES


def test_the_semantic_groups_are_consistent(semantic_groups):
    """No semantic group is empty, and each lists sorted, unique
    identifiers between 0 and 999. Golden retriever and zebra are
    mammals and the tench a fish; the ostrich is not a fish, the bird
    and mammal groups share no category, and every mammal is also in
    the animal group."""
    for name, group in semantic_groups.items():
        ids = group["categories"]
        assert ids, f"{name} is empty"
        assert ids == sorted(set(ids)), f"{name} repeats or is unsorted"
        assert min(ids) >= 0 and max(ids) <= 999, f"{name} is out of range"

    animals = set(semantic_groups["animals"]["categories"])
    birds = set(semantic_groups["birds"]["categories"])
    fish = set(semantic_groups["fish"]["categories"])
    mammals = set(semantic_groups["mammals"]["categories"])

    assert {207, 340} <= mammals and 0 not in mammals
    assert 0 in fish and 9 not in fish
    assert sorted(birds & mammals) == []
    assert sorted(mammals - animals) == []


def test_an_unknown_semantic_group_is_reported(downloader):
    """An unknown semantic group raises and names the group."""
    with pytest.raises(ValueError, match="quadrupeds"):
        downloader._resolve_semantic_categories(["quadrupeds"])


@pytest.mark.integration
def test_the_semantic_groups_still_match_wordnet(semantic_groups):
    """Each group re-derived from WordNet equals the shipped one."""
    wordnet = pytest.importorskip("nltk.corpus").wordnet

    closures = [
        {
            ancestor.name()
            for path in wordnet.synset_from_pos_and_offset(
                "n", int(synset[1:])
            ).hypernym_paths()
            for ancestor in path
        }
        for synset in IMAGENET1K_SYNSETS
    ]

    for name, group in semantic_groups.items():
        anchors = set(group["anchors"])
        derived = [
            index
            for index, closure in enumerate(closures)
            if bool(closure & anchors) is not group.get("complement", False)
        ]
        assert derived == group["categories"], f"{name} has drifted"


def test_split_ratios_name_the_splits_when_splits_are_unset(downloader):
    """Ratios that name a split must cause it to be downloaded.

    Sizing the train portion from the ratio while never fetching
    validation drops the share the caller asked for, and the generated
    boilerplate then reports only the split that was written.
    """
    config = ImageNet1KSubsetConfig(
        split_ratios={"train": 0.75, "validation": 0.25}
    )

    assert downloader._resolve_splits(config) == ["train", "validation"]


def test_explicit_splits_are_used_as_given(downloader):
    """Explicitly requested splits are used as given, and a single
    split given as a string resolves to a one-item list."""
    listed = ImageNet1KSubsetConfig(splits=["validation"])
    named = ImageNet1KSubsetConfig(splits="validation")

    assert downloader._resolve_splits(listed) == ["validation"]
    assert downloader._resolve_splits(named) == ["validation"]


def test_ratios_naming_a_split_that_is_not_requested_are_reported(downloader):
    """Ratios naming a split that was not requested raise."""
    config = ImageNet1KSubsetConfig(
        splits=["train"], split_ratios={"train": 0.75, "validation": 0.25}
    )

    with pytest.raises(ValueError, match="validation"):
        downloader._resolve_splits(config)


def test_train_is_the_default_split(downloader):
    """Without a split request, train is the split downloaded."""
    assert downloader._resolve_splits(ImageNet1KSubsetConfig()) == ["train"]


def test_a_split_imagenet_does_not_publish_is_rejected(downloader):
    """ImageNet-1K publishes train, validation and test."""
    config = ImageNet1KSubsetConfig(splits=["val"])

    with pytest.raises(ValueError, match="val"):
        downloader._resolve_splits(config)


def test_category_details_does_not_answer_with_no_class_names():
    """``get_category_details`` raises when the class names cannot be
    read."""
    import pytest

    from dnndatasets.vision.imagenet1k import ImageNet1KDownloader

    downloader = ImageNet1KDownloader()

    def refuse():
        """Raise RuntimeError as an unreachable hub would."""
        raise RuntimeError("the hub could not be reached")

    downloader.get_category_names = refuse

    with pytest.raises(RuntimeError, match="hub"):
        downloader.get_category_details("vehicles", include_class_names=True)
