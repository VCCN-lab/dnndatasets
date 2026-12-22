"""VGGSound index downloader (Chen et al. 2020).

VGGSound covers ~200K YouTube-derived 10-second clips spanning 310
sound classes (musical instruments, animal vocalisations,
environmental sounds, human actions). What its authors publish is
``vggsound.csv``: a row per segment naming a YouTube identifier, the
start second of the segment, its class, and the train/test split it
belongs to. They publish no audio, and state that the copyright
remains with the original owners of the videos.

This downloader fetches that index, writes it under
``sourcedata/vggsound/`` with its licence, and lists the segments in
an events file per split. Obtaining the audio is left to the reader,
who is subject to YouTube's terms in doing so.

The published file holds 199467 rows over 310 classes and 161810
distinct identifiers, so a video contributes more than one segment
and the identifier alone does not name a row.

Source: https://www.robots.ox.ac.uk/~vgg/data/vggsound/
Index: https://github.com/hche11/VGGSound
"""

import csv
import shutil
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from ..base import (
    BaseDatasetDownloader,
    DatasetInfo,
    DownloadConfig,
    SubsetConfig,
    category_count,
    coerce_subset_config,
    per_category_quota,
)
from ..bids import (
    create_bids_structure,
    create_dataset_description,
    create_events_files,
    write_dataset_description,
)
from ..naming import split_entity
from ..provenance import generated_by, subset_info
from ..utils import download_file_with_progress
from .vggsound_classes import VGGSOUND_CATEGORIES

VGGSOUND_HOMEPAGE = "https://www.robots.ox.ac.uk/~vgg/data/vggsound/"
VGGSOUND_INDEX_REPOSITORY = "https://github.com/hche11/VGGSound"
VGGSOUND_CSV_URL = (
    "https://raw.githubusercontent.com/hche11/VGGSound/master/data/"
    "vggsound.csv"
)

VGGSOUND_NUM_CATEGORIES = 310
# Rows in the file the publisher distributes.
VGGSOUND_NUM_SAMPLES = 199467
VGGSOUND_SEGMENT_SECONDS = 10.0
VGGSOUND_VALID_SPLITS = ("train", "test")

EVENTS_LABEL_SEP = ";"

_SUBDIRECTORY = "vggsound"
_INDEX_NAME = "vggsound.csv"

VGGSOUND_CITATION = (
    "Chen, H., Xie, W., Vedaldi, A., & Zisserman, A. (2020). "
    "VGG-Sound: A large-scale audio-visual dataset. ICASSP 2020, "
    "721-725. https://doi.org/10.1109/ICASSP40776.2020.9053174"
)

VGGSOUND_LICENSE = (
    "CC BY 4.0 (annotations); clip copyright held by the original "
    "owners of the videos"
)


@dataclass(frozen=True)
class VggsoundRow:
    """One 10-second segment as ``vggsound.csv`` lists it.

    Attributes
    ----------
    video_id
        The YouTube identifier the segment is cut from.
    start_seconds
        Where the segment starts in that video.
    label
        The class of the segment. A label may contain a comma of its
        own, as in ``female speech, woman speaking``.
    split
        ``train`` or ``test``, as published.
    """

    video_id: str
    start_seconds: float
    label: str
    split: str

    @property
    def key(self) -> Tuple[str, float]:
        """The identifier and start second that together name a row.

        A video contributes more than one segment, so the identifier
        alone collapses rows the publisher keeps apart.
        """
        return (self.video_id, self.start_seconds)


def parse_vggsound_csv(path: Union[str, Path]) -> List[VggsoundRow]:
    """Read the published index.

    The file carries no header line, and its label field is quoted
    because labels contain commas, so it is read with a CSV
    reader.

    Parameters
    ----------
    path : str or Path
        ``vggsound.csv`` as published.

    Returns
    -------
    list of VggsoundRow
        Every row, in published order.
    """
    rows: List[VggsoundRow] = []
    with open(path, newline="", encoding="utf-8") as handle:
        for fields in csv.reader(handle):
            if not fields:
                continue
            rows.append(_vggsound_row(fields))
    return rows


def _vggsound_row(fields: Sequence[str]) -> VggsoundRow:
    """Build a row from one parsed CSV line."""
    if len(fields) != 4:
        raise ValueError(
            "A VGGSound row holds a video id, a start second, a "
            f"label and a split; got {fields!r}."
        )
    return VggsoundRow(
        video_id=fields[0],
        start_seconds=float(fields[1]),
        label=fields[2].strip(),
        split=fields[3].strip(),
    )


def segment_ref(row: VggsoundRow) -> str:
    """Where a segment is in the source, as its events row names it.

    VGGSound publishes no files: a segment is a YouTube identifier and
    the seconds it spans, and that is what names it both in the events
    file and in a request to leave it out.
    """
    return (
        f"{row.video_id}@{row.start_seconds}-"
        f"{row.start_seconds + VGGSOUND_SEGMENT_SECONDS}"
    )


def select_rows(
    rows: Sequence[VggsoundRow],
    splits: Optional[Sequence[str]] = None,
    categories: Optional[Sequence[str]] = None,
    files_per_category: Optional[int] = None,
    sample_fraction: Optional[float] = None,
    exclude: Iterable[str] = (),
) -> List[VggsoundRow]:
    """Choose which segments to list.

    Parameters
    ----------
    rows : sequence of VggsoundRow
        Rows as published.
    splits : sequence of str, optional
        Keep only rows of these splits. Default keeps every split.
    categories : sequence of str, optional
        Keep only rows of these classes.
    files_per_category : int, optional
        Segments taken from each class; a class holding fewer raises.
    sample_fraction : float, optional
        Share of each class to keep, as a fraction. The share is
        taken once the other filters have been applied.
    exclude : iterable of str, optional
        Segment references to leave out, in the form
        :func:`segment_ref` writes. They are dropped before the
        quotas are worked out, so a class short of its quota by an
        excluded segment fills it from the ones that remain.

    Returns
    -------
    list of VggsoundRow
        The chosen rows, in published order.

    Raises
    ------
    ValueError
        If a named category is not one of the 310 VGGSound
        publishes.
    """
    wanted = _validated_categories(categories)
    kept_splits = set(splits) if splits else None
    excluded = set(exclude)
    eligible = [
        row
        for row in rows
        if (kept_splits is None or row.split in kept_splits)
        and (wanted is None or row.label in wanted)
        and segment_ref(row) not in excluded
    ]
    quotas = _label_quotas(eligible, files_per_category, sample_fraction)
    counts: Dict[str, int] = {}
    kept: List[VggsoundRow] = []

    for row in eligible:
        if counts.get(row.label, 0) >= quotas[row.label]:
            continue
        counts[row.label] = counts.get(row.label, 0) + 1
        kept.append(row)
    return kept


def _label_quotas(
    rows: Sequence[VggsoundRow],
    files_per_category: Optional[int],
    sample_fraction: Optional[float],
) -> Dict[str, int]:
    """How many segments each class may contribute.

    With neither a count nor a share the quota is the population
    itself, and nothing is capped.
    """
    populations: Dict[str, int] = {}
    for row in rows:
        populations[row.label] = populations.get(row.label, 0) + 1
    return {
        label: per_category_quota(count, files_per_category, sample_fraction)
        for label, count in populations.items()
    }


def _validated_categories(
    categories: Optional[Sequence[str]],
) -> Optional[set]:
    """Return the named categories, refusing any VGGSound lacks."""
    if not categories:
        return None
    unknown = sorted(set(categories) - set(VGGSOUND_CATEGORIES))
    if unknown:
        raise ValueError(
            f"{unknown[0]!r} is not a VGGSound category. VGGSound "
            f"publishes {len(VGGSOUND_CATEGORIES)} of them; see "
            "VGGSOUND_CATEGORIES."
        )
    return set(categories)


def category_targets() -> Dict[str, int]:
    """Map every VGGSound class to a stable integer target.

    The classes ship with the package, so a target index does not
    depend on which rows a selection happened to reach.
    """
    return {
        category: index for index, category in enumerate(VGGSOUND_CATEGORIES)
    }


def write_vggsound_sourcedata(
    dataset_dir: Union[str, Path],
    index: Union[str, Path],
) -> Path:
    """Copy the published index into a dataset, with its licence.

    Parameters
    ----------
    dataset_dir : str or Path
        Root of the dataset being written.
    index : str or Path
        The fetched ``vggsound.csv``, copied verbatim. It is
        redistributed under its own licence.

    Returns
    -------
    Path
        The directory the files were written to.
    """
    directory = Path(dataset_dir) / "sourcedata" / _SUBDIRECTORY
    directory.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(index, directory / _INDEX_NAME)
    (directory / "LICENSE").write_text(_licence_text(), encoding="utf-8")
    (directory / "README.txt").write_text(_provenance_text(), encoding="utf-8")
    return directory


def _licence_text() -> str:
    """The terms the authors publish, quoted as they state them."""
    return (
        "The VGG-Sound dataset is available to download for "
        "commercial/research purposes under a Creative Commons "
        "Attribution 4.0 International License (CC BY 4.0). The "
        "copyright remains with the original owners of the video.\n\n"
        "That licence covers this index: the YouTube identifiers, "
        "timestamps, class labels and splits. It does not cover the "
        "audio, which belongs to the people who uploaded the videos "
        "and is obtained subject to YouTube's terms.\n\n"
        f"Terms: {VGGSOUND_HOMEPAGE}\n\n"
        f"Cite VGGSound as:\n\n{VGGSOUND_CITATION}\n"
    )


def _provenance_text() -> str:
    """Where the index came from and when it was fetched."""
    return (
        "VGGSound publishes no audio. What it publishes is this "
        "index: a row per 10-second segment naming a YouTube "
        "identifier, the start second of the segment, its class and "
        "the split it belongs to.\n\n"
        f"Retrieved {date.today().isoformat()} from:\n\n"
        f"  {_INDEX_NAME}  <- {VGGSOUND_CSV_URL}\n\n"
        f"Dataset page: {VGGSOUND_HOMEPAGE}\n"
        f"Index repository: {VGGSOUND_INDEX_REPOSITORY}\n\n"
        f"The published file holds {VGGSOUND_NUM_SAMPLES} rows over "
        f"{VGGSOUND_NUM_CATEGORIES} classes. Labels contain commas, "
        "so the written events separate them with "
        f"{EVENTS_LABEL_SEP!r}.\n\n"
        "See LICENSE for the terms, which cover the index and not "
        "the audio.\n"
    )


@dataclass
class VggsoundSubsetConfig(SubsetConfig):
    """Subset configuration for VGGSound.

    Attributes
    ----------
    splits
        Which of the predefined splits (``"train"``, ``"test"``) to
        list. Default is both.
    num_categories
        Optional cap on how many of the 310 categories to keep.
    files_per_category
        The number of segments taken from each category in each
        split; a category holding fewer raises.
    random_seed
        Seed for reproducible category sampling when
        ``num_categories`` is set.
    """

    splits: List[str] = field(
        default_factory=lambda: list(VGGSOUND_VALID_SPLITS)
    )
    num_categories: Optional[int] = None
    files_per_category: Optional[int] = None
    random_seed: Optional[int] = None

    def __post_init__(self) -> None:
        """Check that at least one split is named and that each is known.

        A singular ``split`` given with the default ``splits`` is read
        as the one-element ``splits``.
        """
        default = list(VGGSOUND_VALID_SPLITS)
        if self.split is not None and list(self.splits or ()) == default:
            self.splits = None
        super().__post_init__()
        if not self.splits:
            raise ValueError(
                "VggsoundSubsetConfig requires at least one split; "
                f"got an empty list. Valid splits: "
                f"{list(VGGSOUND_VALID_SPLITS)}."
            )
        for split in self.splits:
            if split not in VGGSOUND_VALID_SPLITS:
                raise ValueError(
                    f"VGGSound split {split!r} not recognised; "
                    f"valid splits are {list(VGGSOUND_VALID_SPLITS)}."
                )

    def to_suffix(self, include_split: bool = True) -> str:
        """The directory-name fragment for this selection.

        Carries ``split-`` naming the splits in the order requested,
        only when they are not VGGSound's full set, then ``cat-`` and
        ``fpc-`` when a count was asked for.
        """
        parts: List[str] = []
        if list(self.splits) != list(VGGSOUND_VALID_SPLITS):
            parts.append(split_entity(self.splits))
        if self.num_categories is not None:
            parts.append(f"cat-{self.num_categories}")
        if self.files_per_category is not None:
            parts.append(f"fpc-{self.files_per_category}")
        return "_".join(parts)


class VggsoundDownloader(BaseDatasetDownloader):
    """Downloader for the VGGSound index its authors publish."""

    #: The configuration class this dataset selects by.
    subset_config_class = VggsoundSubsetConfig

    #: What VGGSound calls a stimulus's category.
    category_original_name = "label"

    # The index is read whole before anything is selected, so a
    # class's size is known before choosing.
    honours_sample_fraction = True
    honours_item_exclusion = True

    def __init__(
        self,
        config: Optional[DownloadConfig] = None,
        **kwargs: Any,
    ) -> None:
        """Set up the downloader; keywords beyond ``config`` are ignored."""
        super().__init__(config=config)

    @property
    def info(self) -> DatasetInfo:
        """The catalogue entry for ``vggsound``.

        Declares what the source is and how it may be read: its
        description, homepage, licence, citation, the retrieval modes
        it supports and the splits it publishes. Read by the registry
        and by the record written beside every constructed dataset.
        """
        return DatasetInfo(
            name="vggsound",
            description=(
                "VGGSound: an index of 199467 YouTube-derived "
                "10-second segments labelled with 310 sound classes "
                "(musical instruments, animal vocalisations, "
                "environmental sounds, human actions). The authors "
                "publish no audio; the clips stay on YouTube and "
                "belong to their uploaders, so a download writes the "
                "index and leaves obtaining the media to the reader."
            ),
            homepage=VGGSOUND_HOMEPAGE,
            license=VGGSOUND_LICENSE,
            license_id="mixed",
            license_url=VGGSOUND_HOMEPAGE,
            citation=VGGSOUND_CITATION,
            size_gb=0.008,
            num_samples=VGGSOUND_NUM_SAMPLES,
            num_classes=VGGSOUND_NUM_CATEGORIES,
            modality="audio",
            source_urls=(VGGSOUND_CSV_URL,),
            source_ref_form="segment-reference",
            retrieval_modes=("bulk",),
            tasks=["audio-classification", "sound-event-recognition"],
            tags=["audio", "youtube", "index"],
            has_predefined_splits=True,
            available_splits=list(VGGSOUND_VALID_SPLITS),
        )

    def download(
        self,
        output_dir: Optional[str] = None,
        config: Optional[DownloadConfig] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Fetch the published index and write it as a dataset.

        Returns the result dictionary, which carries ``dataset_dir`` and
        this dataset's own counts. The wrapper installed by
        ``BaseDatasetDownloader.__init_subclass__`` adds ``num_stimuli``,
        the README, the citation material and, on request, version
        control, so a subclass is responsible only for the retrieval.
        """
        config = config or self.config
        if config is None:
            raise ValueError("No configuration provided")

        subset_config = _coerce_subset_config(config.subset_config)
        dataset_dir = (
            Path(output_dir) if output_dir else Path(self.get_dataset_dir())
        )
        if not output_dir:
            if not self.check_existing_dataset(kwargs.get("force_download")):
                return {"dataset_dir": str(dataset_dir)}

        create_bids_structure(dataset_dir, create_stimuli_dir=False)
        directory = write_vggsound_sourcedata(
            dataset_dir, self._fetch_index(dataset_dir)
        )
        shutil.rmtree(_fetched_dir(dataset_dir))

        rows = parse_vggsound_csv(directory / _INDEX_NAME)
        written = self._write_events(dataset_dir, rows, subset_config)
        self._write_description(dataset_dir, subset_config)

        return {
            "dataset_dir": str(dataset_dir),
            "num_samples": sum(written.values()),
            "num_segments": sum(written.values()),
            "splits": list(subset_config.splits),
        }

    def _fetch_index(self, dataset_dir: Path) -> Path:
        """Fetch ``vggsound.csv`` into a scratch directory.

        A progress bar is shown when the configuration's
        ``show_progress`` asks for one.
        """
        scratch = _fetched_dir(dataset_dir)
        scratch.mkdir(parents=True, exist_ok=True)
        target = scratch / _INDEX_NAME
        if target.is_file():
            return target
        if not download_file_with_progress(
            VGGSOUND_CSV_URL,
            target,
            show_progress=self.config.show_progress,
        ):
            raise RuntimeError(
                f"Could not fetch {VGGSOUND_CSV_URL}. The index is "
                "published by its authors; a failure here is a "
                "transfer or availability problem; no access "
                "restriction applies."
            )
        return target

    def _write_events(
        self,
        dataset_dir: Path,
        rows: Sequence[VggsoundRow],
        subset_config: "VggsoundSubsetConfig",
    ) -> Dict[str, int]:
        """List the selected segments, one events file per split."""
        targets = category_targets()
        categories = _selected_categories(subset_config)
        written: Dict[str, int] = {}

        for split in subset_config.splits:
            selected = select_rows(
                rows,
                splits=[split],
                categories=categories,
                files_per_category=subset_config.files_per_category,
                sample_fraction=subset_config.sample_fraction,
                exclude=self.excluded_item_refs,
            )
            events = [
                _event_row(row, targets)
                for row in sorted(
                    selected, key=lambda row: (row.label, row.key)
                )
            ]
            if not events:
                continue
            create_events_files(
                dataset_dir=dataset_dir,
                split=split,
                events_data=events,
                metadata=_events_metadata(),
                category_original_name=self.category_original_name,
            )
            written[split] = len(events)
        return written

    def _write_description(
        self,
        dataset_dir: Path,
        subset_config: "VggsoundSubsetConfig",
    ) -> None:
        """Write ``dataset_description.json`` for the written index."""
        description = create_dataset_description(
            name=self.info.name,
            description=self.info.description,
            authors=["Chen, H.", "Xie, W.", "Vedaldi, A.", "Zisserman, A."],
            license=self.info.stated_license,
            homepage=self.info.homepage,
            citation=self.info.citation,
            version=self.info.version,
            subset_info=subset_info(
                subset_config,
                source_splits=self.source_splits,
            ),
            generated_by=generated_by(subset_config),
        )
        write_dataset_description(dataset_dir, description)

    def verify(self, dataset_path: Union[str, Path]) -> bool:
        """Whether ``dataset_path`` holds a dataset this class wrote.

        True when the description is present and at least one events
        file sits at the root, which is the contract every downloader
        here answers.
        """
        dataset_path = Path(dataset_path)
        if not (dataset_path / "dataset_description.json").is_file():
            return False
        return any(dataset_path.glob("events_*.tsv"))


def _fetched_dir(dataset_dir: Path) -> Path:
    """The scratch directory the index is fetched into.

    ``download`` removes it once the index is copied into
    ``sourcedata/``.
    """
    return Path(dataset_dir) / "sourcedata" / _SUBDIRECTORY / "_fetched"


def _selected_categories(
    subset_config: "VggsoundSubsetConfig",
) -> Optional[List[str]]:
    """Return the categories a configuration asks for, or None.

    A named selection is passed through for validation. A count is
    drawn from the shipped class list, so which categories a seed
    picks does not depend on the index.

    Raises
    ------
    ValueError
        If ``categories`` is an empty list, or ``num_categories`` is
        below one or above the 310 classes.
    """
    if subset_config.categories is not None:
        return _named_categories(subset_config.categories)
    if subset_config.num_categories is None:
        return None

    categories = sorted(VGGSOUND_CATEGORIES)
    count = category_count(
        subset_config.num_categories, len(categories), len(categories)
    )
    if subset_config.random_seed is not None:
        import random

        random.Random(subset_config.random_seed).shuffle(categories)
    return categories[:count]


def _named_categories(categories: Sequence[str]) -> List[str]:
    """Return a named selection of categories as a list.

    Raises
    ------
    ValueError
        If the list names no category.
    """
    if not categories:
        raise ValueError(
            "categories is an empty list; name at least one VGGSound "
            "category, or leave categories unset to keep all of them."
        )
    return list(categories)


def _coerce_subset_config(
    incoming: Optional[SubsetConfig],
) -> VggsoundSubsetConfig:
    """Return a VGGSound configuration for whatever was passed."""
    return coerce_subset_config(incoming, VggsoundSubsetConfig)


def _event_row(
    row: VggsoundRow,
    targets: Dict[str, int],
) -> Dict[str, Any]:
    """Describe one segment as an events row."""
    return {
        "source_ref": segment_ref(row),
        "video_id": row.video_id,
        "start_seconds": row.start_seconds,
        "end_seconds": row.start_seconds + VGGSOUND_SEGMENT_SECONDS,
        "category": row.label,
        "target": targets[row.label],
        "split": row.split,
    }


def _events_metadata() -> Dict[str, Dict[str, str]]:
    """Column documentation for the written events files."""
    return {
        "source_ref": {
            "Description": (
                "Where this item is in the source, in the form this "
                "dataset's source_ref_form names"
            ),
            "LongName": "Source Reference",
        },
        "video_id": {
            "Description": (
                "YouTube identifier of the video the segment is cut "
                "from. The media is not included."
            ),
            "LongName": "YouTube Identifier",
        },
        "start_seconds": {
            "Description": "Start of the segment within the video.",
            "LongName": "Segment Start",
            "Units": "s",
        },
        "end_seconds": {
            "Description": (
                "End of the segment, ten seconds after its start."
            ),
            "LongName": "Segment End",
            "Units": "s",
        },
        "category": {
            "Description": (
                "VGGSound class label. A label may contain a comma, "
                "as in 'female speech, woman speaking', which is why "
                f"multi-valued columns use {EVENTS_LABEL_SEP!r}."
            ),
            "LongName": "Sound Class",
        },
        "target": {
            "Description": (
                "Numeric target id (0-309) for the class, from the "
                "shipped class list."
            ),
            "LongName": "Target Class Index",
        },
        "split": {
            "Description": "Published split label (train / test).",
            "LongName": "Dataset Split",
        },
    }
