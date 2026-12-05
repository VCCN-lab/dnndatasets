"""Built-in dataset registrations for dnndatasets.

Call :func:`register_builtin_datasets` to populate
:mod:`dnndatasets.registry` with the dataset downloaders shipped in
this package. The CLI calls this at startup; library users call it
before resolving a dataset by name.
:func:`~dnndatasets.registry.create_dataset_downloader` registers
nothing itself, and raises
:class:`~dnndatasets.registry.UnknownDatasetError` for a name that is
not yet registered.
"""

from dnndatasets.audition.audioset import AudioSetDownloader
from dnndatasets.audition.esc50 import Esc50Downloader
from dnndatasets.audition.fsd50k import Fsd50kDownloader
from dnndatasets.audition.natural_sounds_165 import (
    NaturalSounds165Downloader,
)
from dnndatasets.audition.vggsound import VggsoundDownloader
from dnndatasets.registry import _global_registry, register_dataset
from dnndatasets.vision.digiface1m5 import DigiFace1M5Downloader
from dnndatasets.vision.digiface1m72 import DigiFace1M72Downloader
from dnndatasets.vision.ecoset import EcosetDownloader
from dnndatasets.video.hmdb51 import Hmdb51Downloader
from dnndatasets.video.ucf101 import Ucf101Downloader
from dnndatasets.vision.food101 import Food101Downloader
from dnndatasets.vision.imagenet1k import ImageNet1KDownloader
from dnndatasets.vision.things import ThingsDownloader

BUILTIN_DATASETS = (
    ("digiface1m72", DigiFace1M72Downloader),
    ("digiface1m5", DigiFace1M5Downloader),
    ("imagenet1k", ImageNet1KDownloader),
    ("food101", Food101Downloader),
    ("esc50", Esc50Downloader),
    ("natural-sounds-165", NaturalSounds165Downloader),
    ("audioset", AudioSetDownloader),
    ("vggsound", VggsoundDownloader),
    ("fsd50k", Fsd50kDownloader),
    ("ecoset", EcosetDownloader),
    ("things", ThingsDownloader),
    ("hmdb51", Hmdb51Downloader),
    ("ucf101", Ucf101Downloader),
)


def register_builtin_datasets() -> None:
    """Register every shipped dataset; safe to call repeatedly."""
    for name, downloader_class in BUILTIN_DATASETS:
        if name in _global_registry._datasets:
            continue
        register_dataset(name, downloader_class)
