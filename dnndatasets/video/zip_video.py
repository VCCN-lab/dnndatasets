"""Retrieval of video clips from an archive of class directories.

HMDB51 and UCF101 are each one zip archive of AVI clips, with a
directory per class. Both are read by byte range, so only the selected
clips are transferred. A dataset built on this
supplies the Hugging Face repository holding the archive, the archive's
file name, its leading directory where it has one, and its metadata;
the retrieval is shared. The archive is read at the revision resolved
for the download, which the dataset description records.

The official train/test splits of either dataset are published
separately and are not retrieved, so a set is written as one split.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..base import (
    BaseDatasetDownloader,
    DownloadConfig,
    SubsetConfig,
    coerce_subset_config,
)
from ..bids import (
    create_bids_structure,
    create_events_files,
    write_dataset_description,
)
from ..provenance import generated_by, subset_info
from ..remote_zip import RemoteZip, http_range_fetcher, remote_size
from ..sources import HOST, source_version
from .archive import class_of, select_clips

SPLIT = "all"


def archive_url(repo_id: str, revision: str, filename: str) -> str:
    """Return the address of an archive at one revision of its repository."""
    return f"{HOST}/datasets/{repo_id}/resolve/{revision}/{filename}"


@dataclass
class VideoZipSubsetConfig(SubsetConfig):
    """Which classes and how many clips of each to retrieve.

    Attributes
    ----------
    classes
        Class names to take, as the archive spells them.
    num_classes
        How many classes to take, where they are not named.
    clips_per_class
        Cap on the clips taken from each class.
    """

    classes: Optional[List[str]] = None
    num_classes: Optional[int] = None
    clips_per_class: Optional[int] = None
    random_seed: Optional[int] = 42

    def to_suffix(self, include_split: bool = True) -> str:
        """The directory-name fragment for this selection.

        ``cat-`` counts the classes, whether they were given as a
        number or by name, and ``cpc-`` the clips taken from each.
        """
        parts: List[str] = []
        if self.num_classes:
            parts.append(f"cat-{self.num_classes}")
        elif self.classes:
            parts.append(f"cat-{len(self.classes)}")
        if self.clips_per_class:
            parts.append(f"cpc-{self.clips_per_class}")
        return "_".join(parts)


#: An archive counts classes and clips where a generic
#: configuration counts categories and files.
_RENAMES = {
    "classes": "categories",
    "num_classes": "num_categories",
    "clips_per_class": "files_per_category",
}


def _coerce_subset_config(
    incoming: Optional[SubsetConfig],
) -> VideoZipSubsetConfig:
    """Return an archive-video configuration for whatever was passed."""
    return coerce_subset_config(
        incoming, VideoZipSubsetConfig, renames=_RENAMES
    )


def video_events_metadata() -> Dict[str, Any]:
    """Describe the columns of a video stimulus set's events file."""
    return {
        "source_ref": {
            "Description": (
                "Where this item is in the source, in the form this "
                "dataset's source_ref_form names"
            ),
            "LongName": "Source Reference",
        },
        "identity_folder": {
            "Description": "Class directory holding the clip",
            "LongName": "Class Folder",
        },
        "label": {
            "Description": "Numeric class label over the selected classes",
            "LongName": "Class Label",
        },
        "category": {
            "Description": "Class name as the source archive spells it",
            "LongName": "Category",
        },
        "split": {
            "Description": (
                "Split name. The official splits are published separately "
                "and are not retrieved, so every clip is in one split."
            ),
            "LongName": "Data Split",
        },
        "clip": {
            "Description": "Clip filename within the class directory",
            "LongName": "Clip Filename",
        },
        "database": {
            "Description": "Source dataset",
            "LongName": "Database",
        },
        "stim_file": {
            "Description": "Path to the clip relative to the dataset root",
            "LongName": "Stimulus File",
        },
    }


class ZipVideoDownloader(BaseDatasetDownloader):
    """Retrieves selected clips from a remote zip of class directories."""

    #: The archive's central directory lists every clip, so a
    #: class's size is known before anything is retrieved.
    honours_sample_fraction = True
    honours_item_exclusion = True

    subset_config_renames = _RENAMES

    ARCHIVE_FILE: str = ""
    ARCHIVE_PREFIX: Optional[str] = None
    DATABASE: str = ""
    AUTHORS: tuple = ()

    def __init__(self, config: Optional[DownloadConfig] = None) -> None:
        """Set up the downloader with ``config``."""
        super().__init__(config)

    def _subset(self) -> VideoZipSubsetConfig:
        """Return the subset configuration, defaulting to the whole set."""
        return _coerce_subset_config(
            getattr(self.config, "subset_config", None)
        )

    def download(self, **kwargs: Any) -> Dict[str, Any]:
        """Retrieve the selected clips and write them as a stimulus set."""
        subset = self._subset()
        self.config.subset_config = subset

        url = archive_url(
            self.info.repo_id, self.source_revision, self.ARCHIVE_FILE
        )
        archive = RemoteZip(
            fetch=http_range_fetcher(url), size=remote_size(url)
        )
        entries = {entry.name: entry for entry in archive.entries()}
        wanted = select_clips(
            list(entries),
            prefix=self.ARCHIVE_PREFIX,
            classes=subset.classes,
            num_classes=subset.num_classes,
            clips_per_class=subset.clips_per_class,
            sample_fraction=subset.sample_fraction,
            random_seed=subset.random_seed,
            exclude=self.excluded_item_refs,
        )

        dataset_dir = self.get_dataset_dir()
        paths = create_bids_structure(dataset_dir, create_stimuli_dir=True)
        chosen = sorted(
            {class_of(name, self.ARCHIVE_PREFIX) for name in wanted}
        )
        labels = {name: index for index, name in enumerate(chosen)}

        rows = self._write_clips(
            archive, entries, wanted, Path(paths["stimuli"]), labels
        )

        create_events_files(
            dataset_dir,
            split=SPLIT,
            events_data=sorted(
                rows, key=lambda row: (row["identity_folder"], row["clip"])
            ),
            metadata=video_events_metadata(),
            category_original_name=self.category_original_name,
        )
        write_dataset_description(
            dataset_dir,
            self.create_description(subset, chosen),
        )

        return {
            "dataset_dir": str(dataset_dir),
            "num_clips": len(rows),
            "num_classes": len(chosen),
            "classes": chosen,
        }

    def _write_clips(
        self,
        archive: RemoteZip,
        entries: Dict[str, Any],
        wanted: List[str],
        stimuli_dir: Path,
        labels: Dict[str, int],
    ) -> List[Dict[str, Any]]:
        """Write the selected clips and return their events rows.

        Parameters
        ----------
        archive : RemoteZip
            The archive the clips are read from.
        entries : Dict[str, Any]
            Archive entries by name.
        wanted : List[str]
            Names of the selected entries, in the order written.
        stimuli_dir : Path
            Directory the clips are written under, by split and class.
        labels : Dict[str, int]
            Integer label of each chosen class.

        Returns
        -------
        List[Dict[str, Any]]
            One events row per clip.
        """
        rows: List[Dict[str, Any]] = []
        for name in wanted:
            label = class_of(name, self.ARCHIVE_PREFIX)
            clip = name.rsplit("/", 1)[-1]
            target = stimuli_dir / SPLIT / label
            target.mkdir(parents=True, exist_ok=True)
            (target / clip).write_bytes(archive.read(entries[name]))
            rows.append(
                {
                    "source_ref": name,
                    "identity_folder": label,
                    "label": labels[label],
                    "category": label,
                    "split": SPLIT,
                    "clip": clip,
                    "database": self.DATABASE,
                    "stim_file": f"stimuli/{SPLIT}/{label}/{clip}",
                }
            )
        return rows

    def create_description(
        self, subset: VideoZipSubsetConfig, classes: List[str]
    ) -> Dict[str, Any]:
        """Build the dataset description, with its construction record."""
        from ..bids import create_dataset_description

        return create_dataset_description(
            name=self.info.name,
            description=self.info.description,
            authors=list(self.AUTHORS),
            license=self.info.stated_license,
            homepage=self.info.homepage,
            citation=self.info.citation,
            version=self.info.version,
            subset_info=subset_info(
                subset,
                resolved_categories=classes,
                source_splits=self.source_splits,
            ),
            generated_by=generated_by(subset),
            **source_version(self.info.repo_id, self.source_revision),
        )
