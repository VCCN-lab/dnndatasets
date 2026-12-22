"""UCF101: 13,320 human action clips in 101 classes."""

from ..base import DatasetInfo
from .zip_video import (
    VideoZipSubsetConfig,
    ZipVideoDownloader,
    archive_url,
)

UCF101_REPO_ID = "quchenyuan/UCF101-ZIP"
UCF101_ARCHIVE_FILE = "UCF-101.zip"
UCF101_ARCHIVE_URL = archive_url(UCF101_REPO_ID, "main", UCF101_ARCHIVE_FILE)
UCF101_HOMEPAGE = "https://www.crcv.ucf.edu/data/UCF101.php"


class Ucf101SubsetConfig(VideoZipSubsetConfig):
    """Which UCF101 classes and how many clips of each to retrieve."""


class Ucf101Downloader(ZipVideoDownloader):
    """Retrieves UCF101 clips from its published archive."""

    #: The configuration class this dataset selects by.
    subset_config_class = Ucf101SubsetConfig

    #: What UCF101 calls a stimulus's category.
    category_original_name = "action category"

    ARCHIVE_FILE = UCF101_ARCHIVE_FILE
    ARCHIVE_PREFIX = "UCF-101"
    DATABASE = "UCF101"
    AUTHORS = (
        "Khurram Soomro",
        "Amir Roshan Zamir",
        "Mubarak Shah",
    )

    @property
    def info(self) -> DatasetInfo:
        """The catalogue entry for ``ucf101``.

        Declares what the source is and how it may be read:
        its description, homepage, licence, citation, the
        retrieval modes it supports and the splits it
        publishes. Read by the registry and by the record
        written beside every constructed dataset.
        """
        return DatasetInfo(
            name="ucf101",
            description=(
                "UCF101: 13,320 video clips of 101 human actions, collected "
                "from YouTube. Clips are retrieved from the archive "
                "mirrored at quchenyuan/UCF101-ZIP on the Hugging Face Hub, "
                "read by byte range so that a selection costs its own "
                "clips. The three official train/test splits are published "
                "separately and are not retrieved."
            ),
            homepage=UCF101_HOMEPAGE,
            license="Research use; see the UCF101 terms",
            license_id="custom",
            license_url=UCF101_HOMEPAGE,
            citation=(
                "Soomro, K., Zamir, A. R., & Shah, M. (2012). UCF101: A "
                "dataset of 101 human action classes from videos in the "
                "wild. CRCV-TR-12-01."
            ),
            version="1.0",
            size_gb=6.96,
            num_samples=13320,
            num_classes=101,
            modality="video",
            source_urls=(UCF101_ARCHIVE_URL,),
            repo_id=UCF101_REPO_ID,
            source_ref_form="archive-path",
            retrieval_modes=("bulk",),
            tasks=["action-recognition"],
            has_predefined_splits=False,
            available_splits=["all"],
        )
