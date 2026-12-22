"""HMDB51: 6,766 human action clips in 51 classes."""

from ..base import DatasetInfo
from .zip_video import (
    VideoZipSubsetConfig,
    ZipVideoDownloader,
    archive_url,
)

HMDB51_REPO_ID = "innat/HMDB51"
HMDB51_ARCHIVE_FILE = "hmdb51_org.zip"
HMDB51_ARCHIVE_URL = archive_url(HMDB51_REPO_ID, "main", HMDB51_ARCHIVE_FILE)
HMDB51_HOMEPAGE = "https://serre.lab.brown.edu/hmdb51.html"


class Hmdb51SubsetConfig(VideoZipSubsetConfig):
    """Which HMDB51 classes and how many clips of each to retrieve."""


class Hmdb51Downloader(ZipVideoDownloader):
    """Retrieves HMDB51 clips from its published archive."""

    #: The configuration class this dataset selects by.
    subset_config_class = Hmdb51SubsetConfig

    #: What HMDB51 calls a stimulus's category.
    category_original_name = "action category"

    ARCHIVE_FILE = HMDB51_ARCHIVE_FILE
    ARCHIVE_PREFIX = None
    DATABASE = "HMDB51"
    AUTHORS = (
        "Hildegard Kuehne",
        "Hueihan Jhuang",
        "Estíbaliz Garrote",
        "Tomaso Poggio",
        "Thomas Serre",
    )

    @property
    def info(self) -> DatasetInfo:
        """The catalogue entry for ``hmdb51``.

        Declares what the source is and how it may be read:
        its description, homepage, licence, citation, the
        retrieval modes it supports and the splits it
        publishes. Read by the registry and by the record
        written beside every constructed dataset.
        """
        return DatasetInfo(
            name="hmdb51",
            description=(
                "HMDB51: 6,766 video clips of 51 human actions, collected "
                "from films and public video archives. Clips are retrieved "
                "from the archive mirrored at innat/HMDB51 on the Hugging "
                "Face Hub, read by byte range so that a selection costs "
                "its own clips. The official train/test splits are "
                "published separately and are not retrieved."
            ),
            homepage=HMDB51_HOMEPAGE,
            license="Research use; see the HMDB51 terms",
            license_id="custom",
            license_url=HMDB51_HOMEPAGE,
            citation=(
                "Kuehne, H., Jhuang, H., Garrote, E., Poggio, T., & Serre, "
                "T. (2011). HMDB: A large video database for human motion "
                "recognition. ICCV."
            ),
            version="1.0",
            size_gb=2.1,
            num_samples=6766,
            num_classes=51,
            modality="video",
            source_urls=(HMDB51_ARCHIVE_URL,),
            repo_id=HMDB51_REPO_ID,
            source_ref_form="archive-path",
            retrieval_modes=("bulk",),
            tasks=["action-recognition"],
            has_predefined_splits=False,
            available_splits=["all"],
        )
