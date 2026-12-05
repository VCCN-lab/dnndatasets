"""Tests for rebuilding a methods paragraph from a written dataset.

``generate_boilerplate_from_download`` is exported from
``dnndatasets.api``, backs the ``dnndatasets boilerplate`` command, and
backs ``generate_dataset_boilerplate(..., save_to=...)``, which writes
to a path the caller names. It renders the methods paragraph of the
dataset it is pointed at.

Everything it needs is already in the dataset. ``GeneratedBy`` records
the configuration under the parameter names of the class that produced
it, which are the field names ``BoilerplateConfig`` takes, so the
paragraph is rendered from the description alone, by the same generator
the download path uses.
"""

import json

import pytest

from dnndatasets.citations.dataset_boilerplate import (
    BoilerplateConfig,
    DatasetBoilerplateGenerator,
    generate_boilerplate_from_download,
)

#: A placeholder string that no rendered paragraph contains.
_PLACEHOLDER = "Boilerplate text"
_CITATION = (
    "Bossard, L., Guillaumin, M., & Van Gool, L. (2014). Food-101: "
    "Mining discriminative components with random forests. ECCV."
)


@pytest.fixture
def written_dataset(tmp_path):
    """A dataset directory carrying only its description.

    The paragraph is rebuilt from the record, so a description is all
    the function may require: a caller who has archived the stimuli
    elsewhere can still regenerate the methods text.
    """
    dataset_dir = tmp_path / "ds-food101_split-t_cat-20_fpc-20"
    dataset_dir.mkdir()
    (dataset_dir / "dataset_description.json").write_text(
        json.dumps(
            {
                "Name": "food101",
                "HowToAcknowledge": _CITATION,
                "DatasetVersion": "1.0",
                "SubsetInfo": {
                    "NumCategories": 20,
                    "FilesPerCategory": 20,
                    "RandomSeed": 42,
                    "Splits": ["test"],
                },
                "GeneratedBy": [
                    {
                        "Name": "dnndatasets",
                        "ConfigurationClass": "Food101SubsetConfig",
                        "Configuration": {
                            "num_categories": 20,
                            "files_per_category": 20,
                            "random_seed": 42,
                            "splits": ["test"],
                            "streaming": False,
                            "category_selection_mode": "random",
                        },
                    }
                ],
            }
        )
    )
    return dataset_dir


def test_it_renders_the_same_text_as_the_download_path(written_dataset):
    """The rebuilt paragraph is a full methods paragraph matching the
    one the download path renders, reporting the dataset, category
    count and seed recorded in the description. The LaTeX rendering
    differs from the plain-text one."""
    expected = DatasetBoilerplateGenerator(
        "food101", {"citation": _CITATION}
    ).generate(
        BoilerplateConfig(
            dataset_name="food101",
            version="1.0",
            num_categories=20,
            files_per_category=20,
            random_seed=42,
            splits=["test"],
            streaming=False,
            category_selection_mode="random",
        )
    )

    text = generate_boilerplate_from_download(written_dataset)
    latex = generate_boilerplate_from_download(
        written_dataset, output_format="latex"
    )

    assert text == expected
    assert _PLACEHOLDER not in text
    assert len(text) > 80, "a methods paragraph is longer than this"
    assert "food101" in text
    assert "20" in text, "the number of categories was recorded"
    assert "42" in text, "the seed was recorded"
    assert latex != text


@pytest.mark.parametrize(
    "output_format,expected_keys",
    [
        (
            "dict",
            {
                "description",
                "description_latex",
                "citation",
                "dataset_name",
                "dataset_url",
            },
        ),
        ("both", {"text", "latex", "citation"}),
    ],
)
def test_the_mapping_formats_carry_their_documented_keys(
    written_dataset, output_format, expected_keys
):
    """The mapping formats return their documented keys."""
    result = generate_boilerplate_from_download(
        written_dataset, output_format=output_format
    )

    assert set(result) == expected_keys
    assert _PLACEHOLDER not in json.dumps(result)


def test_a_directory_with_no_description_is_an_error(tmp_path):
    """A directory without a dataset description raises."""
    with pytest.raises(FileNotFoundError, match="dataset_description.json"):
        generate_boilerplate_from_download(tmp_path)


def test_an_unknown_format_is_an_error(written_dataset):
    """An unknown output format raises."""
    with pytest.raises(ValueError, match="nonsense"):
        generate_boilerplate_from_download(
            written_dataset, output_format="nonsense"
        )
