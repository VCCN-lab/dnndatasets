"""Contracts every registered downloader answers in the same way.

Each test is parametrised with one parameter set per implementation,
with the values that differ carried as parameters: the directory a
selection is written to (one per ``to_suffix``; HMDB51 stands for the
archive video datasets), the rebuild of a generic subset configuration
into the dataset's own (one per rebuild: the shared
``coerce_subset_config`` without and with renames, and ESC-50's own),
and the dataset description a downloader writes.
"""

import dataclasses
import importlib
import json
from pathlib import Path
from typing import Optional

import pytest

from dnndatasets.base import DownloadConfig, SubsetConfig
from dnndatasets.registry import create_dataset_downloader, subset_config_class

_EXCLUSION = {"exclude_items": ["a"], "exclude_items_from": "/previous"}

#: Directory names of downloaders whose default selection is named.
#: ImageNet-1K streams by default, and its name says so.
_DEFAULT_NAMES = {
    "food101": "ds-food101_split-train+test_cat-10_seed-42",
    "imagenet1k": "ds-imagenet1k_split-train_cat-30_stream",
}


@pytest.mark.parametrize(
    "name, fields, suffix",
    [
        pytest.param(
            "audioset",
            {"files_per_category": 3, "include_features": True},
            "fpc-3_feat",
            id="audioset",
        ),
        pytest.param(
            "digiface1m5",
            {"num_identities": 1000},
            "ids-1000_seed-42",
            id="digiface1m5",
        ),
        pytest.param(
            "digiface1m72",
            {"num_identities": 500},
            "subset-1_ids-500_seed-42",
            id="digiface1m72",
        ),
        pytest.param(
            "ecoset",
            {
                "splits": ["train"],
                "num_categories": 5,
                "files_per_category": 4,
            },
            "split-train_cat-5_fpc-4",
            id="ecoset",
        ),
        pytest.param(
            "esc50",
            {
                "folds": [1, 2, 3],
                "num_categories": 10,
                "files_per_category": 4,
            },
            "fold-123_cat-10_fpc-4",
            id="esc50",
        ),
        pytest.param(
            "food101",
            {
                "splits": ["train"],
                "num_categories": 5,
                "files_per_category": 4,
            },
            "split-train_cat-5_fpc-4_seed-42",
            id="food101",
        ),
        pytest.param(
            "fsd50k",
            {"num_categories": 5, "files_per_category": 4},
            "cat-5_fpc-4",
            id="fsd50k",
        ),
        pytest.param(
            "hmdb51",
            {"num_classes": 2, "clips_per_class": 1},
            "cat-2_cpc-1_seed-42",
            id="hmdb51",
        ),
        pytest.param(
            "imagenet1k",
            {
                "splits": ["train"],
                "num_categories": 5,
                "files_per_category": 4,
            },
            "split-train_cat-5_fpc-4_stream",
            id="imagenet1k",
        ),
        pytest.param(
            "natural-sounds-165",
            {
                "supercategories": ["EngSpeech", "Music"],
                "files_per_supercategory": 3,
            },
            "super-2_fps-3",
            id="natural-sounds-165",
        ),
        pytest.param(
            "things",
            {"categories": ["aardvark", "banana"]},
            "edition-cc0_cat-aardvark+banana",
            id="things",
        ),
        pytest.param(
            "vggsound",
            {
                "splits": ["train"],
                "num_categories": 10,
                "files_per_category": 4,
            },
            "split-train_cat-10_fpc-4",
            id="vggsound",
        ),
    ],
)
def test_the_directory_name_carries_the_selection(
    name, fields, suffix, tmp_path, readable_name
):
    """Without a subset configuration a set is written to ``ds-<name>``
    in the data directory, followed by the default selection where a
    dataset has one; a selection appends its suffix, which joins the
    parts of the selection with underscores, ending with the seed where
    one is set. Every name then ends with its request id."""
    plain = create_dataset_downloader(
        name, config=DownloadConfig(data_dir=str(tmp_path))
    )
    chosen = create_dataset_downloader(
        name,
        config=DownloadConfig(
            data_dir=str(tmp_path),
            subset_config=subset_config_class(name)(**fields),
        ),
    )

    assert plain.get_dataset_dir().parent == tmp_path
    assert readable_name(plain.get_dataset_dir()) == _DEFAULT_NAMES.get(
        name, f"ds-{name}"
    )
    assert readable_name(chosen.get_dataset_dir()) == f"ds-{name}_{suffix}"


@pytest.mark.parametrize(
    "module_name, fields, defaults",
    [
        pytest.param(
            "dnndatasets.vision.ecoset",
            {
                "categories": ["0001_man"],
                "splits": ["val"],
                "sample_fraction": 0.5,
                **_EXCLUSION,
            },
            {"splits": ["train", "val", "test"]},
            id="ecoset",
        ),
        pytest.param(
            "dnndatasets.audition.esc50",
            {"files_per_category": 3, "random_seed": 42},
            {"folds": [1, 2, 3, 4, 5], "num_categories": None},
            id="esc50",
        ),
        pytest.param(
            "dnndatasets.video.zip_video",
            {"sample_fraction": 0.5, **_EXCLUSION},
            {"random_seed": 42},
            id="hmdb51-ucf101",
        ),
    ],
)
def test_a_generic_configuration_survives_the_rebuild(
    module_name, fields, defaults
):
    """A generic subset configuration is rebuilt into the dataset's own
    with every field the caller set kept. A field nobody set, or no
    configuration at all, takes the dataset's default, and the
    dataset's own configuration is returned as the same object."""
    coerce = importlib.import_module(module_name)._coerce_subset_config

    coerced = coerce(SubsetConfig(**fields))

    assert type(coerced) is not SubsetConfig
    for name, value in {**defaults, **fields}.items():
        assert getattr(coerced, name) == value, name
    for empty in (None, SubsetConfig()):
        rebuilt = coerce(empty)
        assert type(rebuilt) is type(coerced)
        for name, value in defaults.items():
            assert getattr(rebuilt, name) == value, name
    assert coerce(coerced) is coerced


def test_the_archive_rebuild_keeps_the_names_it_renames():
    """An archive counts classes and clips where a configuration
    counts categories and files. num_categories is declared by the
    datasets that offer it, and the generic configuration lacks it, so
    it is given here the way one of those declares it."""
    from dnndatasets.video.zip_video import _coerce_subset_config

    @dataclasses.dataclass
    class _CountsCategories(SubsetConfig):
        """A subset configuration that declares num_categories."""

        num_categories: Optional[int] = None

    coerced = _coerce_subset_config(
        _CountsCategories(
            categories=["wave"], num_categories=2, files_per_category=3
        )
    )

    assert coerced.classes == ["wave"]
    assert coerced.num_classes == 2
    assert coerced.clips_per_class == 3


@pytest.mark.parametrize("name", ["esc50"])
def test_the_written_description_names_the_dataset(name, tmp_path):
    """The written description names the dataset and carries its
    licence and a summary of its contents."""
    downloader = create_dataset_downloader(
        name, config=DownloadConfig(data_dir=str(tmp_path))
    )

    description_path = downloader.write_dataset_description(
        dataset_dir=tmp_path / f"ds-{name}"
    )

    payload = json.loads(Path(description_path).read_text())
    assert payload["Name"] == name
    assert payload["License"]
    assert payload["Description"]
