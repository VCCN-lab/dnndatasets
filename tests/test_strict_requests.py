"""Requests the package cannot honour are refused.

Each test names a request that is either invalid or names something
that does not exist, and checks that the package raises. A run that
completes therefore did what was asked.
"""

import json

import pandas as pd
import pytest

from dnndatasets.base import DownloadConfig
from dnndatasets.citations.dataset_boilerplate import BoilerplateMixin
from dnndatasets.data_loaders import DNNDatasetLoader
from dnndatasets.registry import (
    create_dataset_downloader,
    get_dataset_downloader,
    get_dataset_info,
)
from dnndatasets.vision.digiface1m5 import DigiFace1M5Downloader
from dnndatasets.vision.food101 import (
    Food101Downloader,
    Food101SubsetConfig,
)
from dnndatasets.vision.imagenet1k import (
    ImageNet1KDownloader,
    ImageNet1KSubsetConfig,
)


def _write_dataset(directory, events_files):
    """Write a dataset description and the named events files."""
    directory.mkdir(parents=True)
    description = {"Name": "TestDataset", "BIDSVersion": "1.0.0"}
    (directory / "dataset_description.json").write_text(
        json.dumps(description)
    )
    events = pd.DataFrame(
        {
            "onset": [0.0, 0.0],
            "duration": [1.0, 1.0],
            "stim_file": ["stimuli/a.jpg", "stimuli/b.jpg"],
            "label": [0, 1],
        }
    )
    for name in events_files:
        events.to_csv(directory / name, sep="\t", index=False)
    return directory


@pytest.fixture
def food101(tmp_path, monkeypatch):
    """A Food-101 downloader whose names resolve offline."""
    instance = Food101Downloader(config=DownloadConfig(data_dir=tmp_path))
    monkeypatch.setattr(
        instance,
        "get_category_names",
        instance._get_fallback_category_names,
    )
    return instance


def test_an_unregistered_dataset_has_no_info():
    """Asking for the info of an unregistered name raises KeyError."""
    with pytest.raises(KeyError, match="no-such-dataset"):
        get_dataset_info("no-such-dataset")


def test_an_unregistered_dataset_has_no_downloader():
    """Asking for a downloader of an unregistered name raises KeyError."""
    with pytest.raises(KeyError, match="no-such-dataset"):
        create_dataset_downloader("no-such-dataset")


def test_an_unregistered_dataset_has_no_downloader_class():
    """Looking up the class of an unregistered name raises KeyError."""
    with pytest.raises(KeyError, match="no-such-dataset"):
        get_dataset_downloader("no-such-dataset")


def test_a_missing_split_file_is_not_replaced_by_another(tmp_path):
    """A split without its events file raises; no other file is read."""
    directory = _write_dataset(
        tmp_path / "ds-test", ["events_train.tsv", "events.tsv"]
    )
    loader = DNNDatasetLoader(directory)

    with pytest.raises(FileNotFoundError, match="events_val.tsv"):
        loader.load_events("val")


def test_an_unknown_category_selection_mode_is_refused():
    """A selection mode the package does not implement raises."""
    with pytest.raises(ValueError, match="randm"):
        ImageNet1KSubsetConfig(category_selection_mode="randm")


def test_imagenet_hierarchy_modes_are_accepted():
    """ImageNet-1K also takes the two hierarchy traversal modes."""
    for mode in ("depth_first", "breadth_first"):
        config = ImageNet1KSubsetConfig(category_selection_mode=mode)
        assert config.category_selection_mode == mode


def test_an_unknown_identity_selection_mode_is_refused(tmp_path):
    """DigiFace downloaders raise for a selection mode they lack."""
    with pytest.raises(ValueError, match="randm"):
        DigiFace1M5Downloader(
            config=DownloadConfig(data_dir=tmp_path),
            selection_mode="randm",
        )


def test_zero_food101_categories_are_refused(food101):
    """``num_categories=0`` raises for Food-101 as well."""
    with pytest.raises(ValueError, match="num_categories"):
        food101._resolve_category_selection(
            Food101SubsetConfig(num_categories=0)
        )


def test_an_unknown_keyword_is_refused(tmp_path):
    """A keyword argument no configuration field takes raises."""
    with pytest.raises(TypeError, match="no_such_option"):
        ImageNet1KDownloader(
            config=DownloadConfig(data_dir=tmp_path), no_such_option=1
        )


def test_the_streaming_argument_reaches_the_configuration(tmp_path):
    """``streaming=True`` is recorded when the configuration is silent."""
    downloader = ImageNet1KDownloader(
        config=DownloadConfig(
            data_dir=tmp_path, subset_config=ImageNet1KSubsetConfig()
        ),
        streaming=True,
    )

    assert downloader.config.subset_config.streaming is True


def test_streaming_without_a_subset_configuration_is_recorded(tmp_path):
    """``streaming=True`` creates a configuration that records it."""
    downloader = ImageNet1KDownloader(
        config=DownloadConfig(data_dir=tmp_path), streaming=True
    )

    assert isinstance(downloader.config.subset_config, ImageNet1KSubsetConfig)
    assert downloader.config.subset_config.streaming is True


def test_conflicting_streaming_requests_are_refused(tmp_path):
    """``streaming=True`` against an explicit ``False`` raises."""
    with pytest.raises(ValueError, match="streaming"):
        ImageNet1KDownloader(
            config=DownloadConfig(
                data_dir=tmp_path,
                subset_config=ImageNet1KSubsetConfig(streaming=False),
            ),
            streaming=True,
        )


class _Describer(BoilerplateMixin):
    """A boilerplate source with fixed text."""

    def generate_boilerplate(self, output_format="text", **kwargs):
        """Return fixed text for any format."""
        return "Fixed boilerplate."


def test_an_unknown_boilerplate_format_is_refused(tmp_path):
    """``save_boilerplate`` raises for a format it does not write."""
    target = tmp_path / "methods.docx"

    with pytest.raises(ValueError, match="docx"):
        _Describer().save_boilerplate(target, format="docx")
    assert not target.exists()
