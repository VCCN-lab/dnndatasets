"""Flat public surface for dnndatasets.vision."""

from dnndatasets.vision.digiface1m5 import (
    DigiFace1M5Downloader,
    DigiFace1M5SubsetConfig,
)
from dnndatasets.vision.digiface1m72 import (
    DigiFace1M72Downloader,
    DigiFace1M72SubsetConfig,
    get_digiface1m72_config,
)
from dnndatasets.vision.ecoset import (
    EcosetDownloader,
    EcosetSubsetConfig,
)
from dnndatasets.vision.things import (
    ThingsDownloader,
    ThingsSubsetConfig,
)
from dnndatasets.vision.food101 import (
    Food101Downloader,
    Food101SubsetConfig,
    get_food101_config,
)
from dnndatasets.vision.imagenet1k import (
    ImageNet1KDownloader,
    ImageNet1KSubsetConfig,
    get_imagenet1k_config,
    get_imagenet1k_wordnet_config,
)

__all__ = [
    "DigiFace1M5Downloader",
    "DigiFace1M5SubsetConfig",
    "DigiFace1M72Downloader",
    "DigiFace1M72SubsetConfig",
    "EcosetDownloader",
    "EcosetSubsetConfig",
    "ThingsDownloader",
    "ThingsSubsetConfig",
    "Food101Downloader",
    "Food101SubsetConfig",
    "ImageNet1KDownloader",
    "ImageNet1KSubsetConfig",
    "get_digiface1m72_config",
    "get_food101_config",
    "get_imagenet1k_config",
    "get_imagenet1k_wordnet_config",
]
