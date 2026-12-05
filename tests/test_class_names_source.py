"""Tests for where ImageNet-1K and Food-101 class names come from.

The names are read from the dataset itself. When the Hugging Face Hub
cannot be reached, the error propagates and no names are substituted.
"""

import pytest

from dnndatasets.base import DownloadConfig


@pytest.mark.parametrize(
    "module_name, class_name",
    [
        pytest.param(
            "dnndatasets.vision.imagenet1k",
            "ImageNet1KDownloader",
            id="imagenet1k",
        ),
        pytest.param(
            "dnndatasets.vision.food101", "Food101Downloader", id="food101"
        ),
    ],
)
def test_class_names_are_unavailable_rather_than_guessed(
    tmp_path, monkeypatch, module_name, class_name
):
    """Without the dataset, the names are absent, not approximated or
    vendored."""
    import importlib

    import datasets

    def refuse(*args, **kwargs):
        """Raise OSError as an unreachable Hub would."""
        raise OSError("the hub is unreachable")

    monkeypatch.setattr(datasets, "load_dataset", refuse)
    downloader_class = getattr(
        importlib.import_module(module_name), class_name
    )
    downloader = downloader_class(config=DownloadConfig(data_dir=tmp_path))

    with pytest.raises(OSError):
        downloader.get_category_names()


def test_food101_reads_its_names_without_fetching_the_split(
    tmp_path, monkeypatch
):
    """Food-101's names are read from a streaming handle.

    Hugging Face resolves a sliced split such as ``train[:1]`` by
    downloading the split's parquet files and then slicing, which
    fetches the 75,750 images of Food-101's training split. The
    streaming handle carries the same names and fetches no images.
    """
    import datasets

    from dnndatasets.vision.food101 import Food101Downloader

    seen = {}

    class Handle:
        """Stand in for a streaming dataset carrying one label name."""

        features = {"label": type("Labels", (), {"names": ["pizza"]})}

    def record(*args, **kwargs):
        """Record the load arguments and return the stand-in handle."""
        seen.update(kwargs)
        seen["path"] = args[0] if args else kwargs.get("path")
        return Handle()

    monkeypatch.setattr(datasets, "load_dataset", record)
    downloader = Food101Downloader(config=DownloadConfig(data_dir=tmp_path))

    downloader.get_category_names()

    assert seen.get("streaming") is True
    assert "[" not in str(seen.get("split"))
