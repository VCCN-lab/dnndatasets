"""Tests for choosing between streaming and bulk retrieval.

Some sources can be read either way: Hugging Face mirrors can stream
individual items or materialise a split. Others cannot. ESC-50,
FSD50K, Natural-Sounds-165, ecoset and DigiFace are published as
archives, which must be fetched whole, and VGGSound is read from a
streaming mirror with no bulk form.

Each dataset therefore declares the modes it supports, and asking for
one it does not support is refused.
"""

import pytest

from dnndatasets.base import DownloadConfig
from dnndatasets.registry import (
    create_dataset_downloader,
    get_dataset_info,
    list_available_datasets,
)

RETRIEVAL_MODES = ("stream", "bulk")


def test_every_dataset_declares_how_it_can_be_retrieved():
    """Every registered dataset declares its retrieval modes, and each
    declared mode is a known one."""
    for name in sorted(list_available_datasets()):
        modes = get_dataset_info(name).retrieval_modes
        assert modes, f"{name} declares no retrieval mode"
        unknown = sorted(set(modes) - set(RETRIEVAL_MODES))
        assert unknown == [], f"{name} declares {unknown}"


def test_an_archive_only_source_refuses_streaming(tmp_path):
    """An archive-only source refuses a request to stream, whether it
    arrives as ``mode`` or as the streaming flag on the subset
    config."""
    from dnndatasets.audition.esc50 import Esc50SubsetConfig

    by_mode = create_dataset_downloader(
        "esc50", config=DownloadConfig(data_dir=tmp_path, mode="stream")
    )
    config = DownloadConfig(
        data_dir=tmp_path, subset_config=Esc50SubsetConfig()
    )
    config.subset_config.streaming = True
    by_flag = create_dataset_downloader("esc50", config=config)

    for downloader in (by_mode, by_flag):
        with pytest.raises(ValueError, match="bulk"):
            downloader.resolve_retrieval_mode()


def test_the_default_is_what_the_source_declares_first(tmp_path):
    """Without a request, the source's first declared mode is used:
    bulk for ESC-50, and stream for ImageNet-1K, whose unset streaming
    flag is then set."""
    from dnndatasets.vision.imagenet1k import ImageNet1KSubsetConfig

    esc50 = create_dataset_downloader(
        "esc50", config=DownloadConfig(data_dir=tmp_path)
    )
    config = DownloadConfig(
        data_dir=tmp_path, subset_config=ImageNet1KSubsetConfig()
    )
    imagenet = create_dataset_downloader("imagenet1k", config=config)

    assert esc50.resolve_retrieval_mode() == "bulk"
    assert imagenet.resolve_retrieval_mode() == "stream"
    assert config.subset_config.streaming is True


def test_mode_wins_over_the_flag_when_both_are_given(tmp_path):
    """``mode`` is the newer and more explicit of the two."""
    from dnndatasets.vision.food101 import Food101SubsetConfig

    config = DownloadConfig(
        data_dir=tmp_path,
        subset_config=Food101SubsetConfig(streaming=True),
        mode="bulk",
    )
    downloader = create_dataset_downloader("food101", config=config)

    assert downloader.resolve_retrieval_mode() == "bulk"
    assert config.subset_config.streaming is False


def test_an_explicit_refusal_of_streaming_is_respected(tmp_path):
    """``streaming=False`` must mean bulk, not "nothing was asked".

    ImageNet-1K declares ``("stream", "bulk")``, so an explicit False
    has to be told apart from an unset flag, which takes the source's
    first declared mode. A materialised ImageNet-1K download is the one
    whose items are drawn under the seed, and this field is how a caller
    asks for it.
    """
    from dnndatasets.vision.imagenet1k import ImageNet1KSubsetConfig

    config = DownloadConfig(
        data_dir=tmp_path,
        subset_config=ImageNet1KSubsetConfig(streaming=False),
    )
    downloader = create_dataset_downloader("imagenet1k", config=config)

    assert downloader.resolve_retrieval_mode() == "bulk"
    assert config.subset_config.streaming is False
