"""Flat public surface for dnndatasets.audition."""

from dnndatasets.audition.audioset import (
    AudioSetDownloader,
    AudioSetSubsetConfig,
)
from dnndatasets.audition.esc50 import Esc50Downloader, Esc50SubsetConfig
from dnndatasets.audition.fsd50k import (
    Fsd50kDownloader,
    Fsd50kSubsetConfig,
)
from dnndatasets.audition.natural_sounds_165 import (
    NaturalSounds165Downloader,
    NaturalSounds165SubsetConfig,
)
from dnndatasets.audition.vggsound import (
    VggsoundDownloader,
    VggsoundSubsetConfig,
)

__all__ = [
    "AudioSetDownloader",
    "AudioSetSubsetConfig",
    "Esc50Downloader",
    "Esc50SubsetConfig",
    "Fsd50kDownloader",
    "Fsd50kSubsetConfig",
    "NaturalSounds165Downloader",
    "NaturalSounds165SubsetConfig",
    "VggsoundDownloader",
    "VggsoundSubsetConfig",
]
