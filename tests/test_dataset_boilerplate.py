"""Tests for the methods paragraph written beside a constructed set.

The specification is machine-readable, so it is rendered as prose when
a dataset is written. The plain-text and LaTeX files carry the same
paragraph, and it names the WordNet node a selection came from, the
depth bound on it, the dataset it excluded, and how the items were
distributed across the splits: what a reader needs to repeat the
selection.
"""

import re

import pytest

from dnndatasets.citations.dataset_boilerplate import (
    BoilerplateConfig,
    DatasetBoilerplateGenerator,
)


@pytest.fixture
def generator():
    """A boilerplate generator for ImageNet-1K metadata."""
    return DatasetBoilerplateGenerator(
        "imagenet1k",
        {
            "name": "ImageNet-1K",
            "description": "1000 object categories.",
            "citation": "Russakovsky et al. IJCV 2015",
            "homepage": "https://image-net.org/",
        },
    )


@pytest.fixture
def config():
    """A specification with a WordNet node, exclusion and ratios."""
    return BoilerplateConfig(
        dataset_name="imagenet1k",
        version="1.0",
        splits=["train", "validation"],
        num_categories=37,
        files_per_category=8,
        category_selection_mode="random",
        random_seed=42,
        parent_category="vehicle",
        max_depth=2,
        split_ratios={"train": 0.75, "validation": 0.25},
        exclude_existing_dataset="/data/ds-imagenet1k_cat-350_fpc-72",
        streaming=True,
    )


def _words(text):
    """Strip LaTeX markup so the two renderings can be compared."""
    text = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\[a-zA-Z]+", " ", text)
    text = text.replace("\\_", "_").replace("\\&", "&").replace("\\%", "%")
    return re.sub(r"\s+", " ", text).strip()


def test_the_plain_text_and_the_latex_carry_the_same_narrative(
    generator, config
):
    """Both renderings carry the same narrative, up to LaTeX markup,
    and it appears in the plain-text and the LaTeX files. The
    plain-text file reads as prose with no key-value listing."""
    plain = _words(generator.narrative(config))
    latex = _words(generator.narrative(config, escape=True))
    written = generator.generate(config)

    assert plain == latex
    assert plain in _words(written)
    assert plain in _words(generator.generate_latex(config))
    assert "We selected" in written
    for listing in (
        "Number of categories:",
        "Files per category:",
        "Random seed:",
        "Download mode:",
    ):
        assert listing not in written


def test_the_narrative_states_the_specification(generator, config):
    """The narrative names the WordNet node and its depth bound, and
    the dataset whose items were excluded; it states the seed,
    selection mode and counts, and distributes the items across the
    splits, eight per category at 0.75/0.25 being six and two. It
    mentions streaming only for a streamed set."""
    narrative = generator.narrative(config)

    assert "vehicle" in narrative
    assert "depth" in narrative
    assert "exclud" in narrative.lower()
    assert "ds-imagenet1k_cat-350_fpc-72" in narrative
    assert "random" in narrative.lower()
    for value in ("42", "37", "8", "6", "2", "0.75"):
        assert value in narrative, value
    assert "stream" in narrative.lower()

    config.streaming = False
    assert "stream" not in generator.narrative(config).lower()


def test_a_bare_configuration_still_reads_as_a_sentence(generator):
    """A configuration naming only the dataset gives a full sentence."""
    narrative = generator.narrative(
        BoilerplateConfig(dataset_name="imagenet1k")
    )

    assert narrative.strip()
    assert narrative.strip().endswith(".")


def test_the_latex_escapes_what_latex_needs_escaped(generator):
    """The LaTeX rendering escapes every underscore."""
    narrative = generator.narrative(
        BoilerplateConfig(
            dataset_name="imagenet1k",
            exclude_existing_dataset="/data/ds-imagenet1k_cat-350",
        ),
        escape=True,
    )

    assert "\\_" in narrative
    assert re.search(r"(?<!\\)_", narrative) is None


def test_the_narrative_names_a_split_the_ratios_left_out(generator):
    """A split with no ratio of its own still receives items, so a
    paragraph that omits it understates the set it describes."""
    config = BoilerplateConfig(
        dataset_name="imagenet1k",
        splits=["train", "validation"],
        files_per_category=100,
        split_ratios={"train": 0.9},
    )

    narrative = generator.narrative(config)

    assert "train (90)" in narrative
    assert "validation (10)" in narrative
