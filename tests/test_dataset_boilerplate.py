"""Tests for the methods paragraph written beside a constructed set.

The specification is machine-readable, so it is rendered as prose when
a dataset is written. The plain-text and LaTeX files carry the same
paragraph, and it names the WordNet node a selection came from, the
depth bound on it, the dataset it excluded, and how the items were
distributed across the splits: what a reader needs to repeat the
selection.
"""

import json
import re
from types import SimpleNamespace

import pytest

from dnndatasets.api import (
    DownloadConfig,
    ImageNet1KDownloader,
    ImageNet1KSubsetConfig,
    generate_boilerplate_from_download,
    save_citation_boilerplate_on_download,
)
from dnndatasets.citations.dataset_boilerplate import (
    BoilerplateConfig,
    DatasetBoilerplateGenerator,
    config_from_downloader,
)

# Eight ImageNet-1K classes, two from each of four semantic groups.
_LISTED = [
    "n02099601",
    "n02504458",
    "n01531178",
    "n01843383",
    "n04285008",
    "n03930630",
    "n03481172",
    "n04154565",
]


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


@pytest.fixture
def listed():
    """A specification naming its categories, split 2/3 to 1/3."""
    return BoilerplateConfig(
        dataset_name="imagenet1k",
        splits=["train", "validation"],
        categories=list(_LISTED),
        files_per_category=6,
        split_ratios={"train": 2 / 3, "validation": 1 / 3},
        category_selection_mode="sequential",
        random_seed=42,
        item_selection="seeded",
    )


def test_the_latex_description_ends_its_sentence(listed):
    """A declared description without a full stop is closed before the
    paragraph that follows it."""
    generator = DatasetBoilerplateGenerator(
        "imagenet1k",
        {
            "name": "imagenet1k",
            "description": "1000 object categories",
            "citation": "Russakovsky et al. IJCV 2015",
        },
    )

    latex = generator.generate_latex(listed)

    assert "1000 object categories. We used" in latex


def test_the_latex_section_cites_the_source_once_inline(generator, listed):
    """With a citation, the LaTeX section cites the source with one
    ``\\citep`` inside the first sentence, in place of the free-text
    citation."""
    section = generator.generate_latex_section(listed, include_citation=True)

    assert section.count("\\citep") == 1
    assert "We used ImageNet-1K \\citep{imagenet1k}." in section
    assert "Russakovsky et al." not in section
    assert not any(
        line.startswith(" \\citep") for line in section.splitlines()
    )


def test_a_listed_selection_is_counted_and_named(generator, listed):
    """Categories given as a list are counted and named; the selection
    mode, which a list leaves without effect, is not described."""
    narrative = generator.narrative(listed)

    assert "We selected 8 categories" in narrative
    for synset in _LISTED:
        assert synset in narrative
    assert "taken in order" not in narrative


def test_the_seed_is_named_where_it_drew_the_items(generator, listed):
    """The seed is named for items drawn under it, and a set read in
    the source's order says so."""
    assert "seed=42" in generator.narrative(listed)

    listed.item_selection = "source-order"
    narrative = generator.narrative(listed)

    assert "seed=42" not in narrative
    assert "in the order the source lists them" in narrative


def test_simple_ratios_are_written_as_fractions(generator, listed):
    """Ratios of 2/3 and 1/3 read as fractions, not as six-digit
    decimals."""
    narrative = generator.narrative(listed)

    assert "train (4) and validation (2)" in narrative
    assert "a ratio of 2/3 to 1/3" in narrative
    assert "0.666667" not in narrative


def test_a_downloader_passes_its_listed_categories_on():
    """The categories an ImageNet-1K configuration lists reach the
    boilerplate configuration."""
    downloader = SimpleNamespace(
        info=SimpleNamespace(name="imagenet1k", version=None),
        config=SimpleNamespace(
            subset_config=ImageNet1KSubsetConfig(
                categories=list(_LISTED), files_per_category=6
            )
        ),
    )

    assert config_from_downloader(downloader).categories == _LISTED


def test_the_written_paragraph_names_the_seed_the_record_carries(tmp_path):
    """The paragraph written at download time takes the item selection
    from the set's own record, and names the seed it was drawn
    under."""
    downloader = ImageNet1KDownloader(
        config=DownloadConfig(
            data_dir=tmp_path,
            subset_config=ImageNet1KSubsetConfig(
                categories=list(_LISTED),
                files_per_category=6,
                splits=["train", "validation"],
                split_ratios={"train": 2 / 3, "validation": 1 / 3},
                random_seed=42,
            ),
        )
    )
    dataset_dir = tmp_path / "ds-imagenet1k"
    dataset_dir.mkdir()
    record = {"Name": "imagenet1k", "SubsetInfo": {"ItemSelection": "seeded"}}
    (dataset_dir / "dataset_description.json").write_text(json.dumps(record))

    save_citation_boilerplate_on_download(downloader, dataset_dir, {})

    citation = dataset_dir / "sourcedata" / "citation"
    for name in ("boilerplate.tex", "boilerplate.txt"):
        assert "seed=42" in (citation / name).read_text(), name


def test_a_rebuilt_paragraph_names_the_listing_and_seed(tmp_path):
    """A paragraph rebuilt from a written record names the listed
    categories and the seed the record says drew the items."""
    record = {
        "Name": "imagenet1k",
        "HowToAcknowledge": "Russakovsky et al. IJCV 2015",
        "GeneratedBy": [
            {
                "Name": "DNNDatasets",
                "Configuration": {
                    "categories": list(_LISTED),
                    "files_per_category": 6,
                    "random_seed": 42,
                },
            }
        ],
        "SubsetInfo": {"ItemSelection": "seeded"},
    }
    (tmp_path / "dataset_description.json").write_text(json.dumps(record))

    paragraph = generate_boilerplate_from_download(tmp_path)

    assert "We selected 8 categories" in paragraph
    assert "seed=42" in paragraph
