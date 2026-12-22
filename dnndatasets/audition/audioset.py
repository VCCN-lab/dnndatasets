"""AudioSet index downloader (Gemmeke et al. 2017).

Google publishes AudioSet in two forms and neither of them is audio.
The first is a set of CSVs naming, for each 10-second segment, a
YouTube identifier, its start and end second, and the identifiers of
the sound classes present in it. The second is 128-dimensional VGGish
embeddings, one per second of each segment, in TensorFlow record
files. The clips themselves stay on YouTube and belong to the people
who uploaded them.

This downloader fetches those published files, writes them under
``sourcedata/audioset/`` with their licences, and lists the segments
in an events file per split. Obtaining the audio is left to the
reader, who is subject to YouTube's terms in doing so.

The segment CSVs and the class vocabulary are released under CC BY
4.0. The ontology is released separately under CC BY-SA 4.0.

Source: https://research.google.com/audioset/
Ontology: https://github.com/audioset/ontology
"""

import csv
import importlib.util
import shutil
from dataclasses import dataclass, field
from datetime import date
from importlib import import_module
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

from ..base import (
    BaseDatasetDownloader,
    DatasetInfo,
    DownloadConfig,
    SubsetConfig,
    coerce_subset_config,
    per_category_quota,
)
from ..bids import (
    create_bids_structure,
    create_dataset_description,
    create_events_files,
    write_dataset_description,
)
from ..events import CATEGORY_SEPARATOR
from ..naming import category_entity, fraction_entity, split_entity
from ..provenance import generated_by, subset_info
from ..utils import download_file_with_progress

AUDIOSET_HOMEPAGE = "https://research.google.com/audioset/"
AUDIOSET_ONTOLOGY_HOMEPAGE = "https://github.com/audioset/ontology"

# Google serve the same corpus from three regions.
AUDIOSET_REGIONS = ("us", "eu", "asia")
_BASE_URL = "http://storage.googleapis.com/{region}_audioset/youtube_corpus/v1"

AUDIOSET_VALID_SPLITS = ("eval", "balanced_train", "unbalanced_train")
AUDIOSET_ONTOLOGY_URL = (
    "https://raw.githubusercontent.com/audioset/ontology/master/"
    "ontology.json"
)
AUDIOSET_NUM_CLASSES = 527

# Every segment is the same length, so the duration is a property of
# the corpus.
AUDIOSET_SEGMENT_SECONDS = 10.0

# One embedding per second, 128 dimensions, quantised to a byte each.
EMBEDDING_WIDTH = 128
EMBEDDING_RATE_HZ = 1

#: What separates a segment's labels in its events row.
EVENTS_LABEL_SEP = CATEGORY_SEPARATOR

FEATURES_EXTRA_HINT = (
    "Reading the published embeddings needs TensorFlow, which is an "
    "optional dependency: install it with "
    "`uv sync --extra tensorflow`."
)

_SUBDIRECTORY = "audioset"
_COMMENT_PREFIX = "#"
_COUNT_KEY = "num_ytids"

AUDIOSET_CITATION = (
    "Gemmeke, J. F., Ellis, D. P. W., Freedman, D., Jansen, A., "
    "Lawrence, W., Moore, R. C., Plakal, M., & Ritter, M. (2017). "
    "Audio Set: An ontology and human-labeled dataset for audio "
    "events. ICASSP 2017, 776-780. "
    "https://doi.org/10.1109/ICASSP.2017.7952261"
)

AUDIOSET_LICENSE = (
    "CC BY 4.0 (segments and class vocabulary); "
    "ontology CC BY-SA 4.0; clip copyright held by the uploaders"
)


def csv_url(split: str, region: str = "us") -> str:
    """Return the published URL of a split's segment CSV.

    Parameters
    ----------
    split : str
        One of :data:`AUDIOSET_VALID_SPLITS`.
    region : str, optional
        Which of :data:`AUDIOSET_REGIONS` to read from.

    Raises
    ------
    ValueError
        If the split or the region is not one Google publishes.
    """
    _reject_unknown_split(split)
    _reject_unknown_region(region)
    base = _BASE_URL.format(region=region)
    return f"{base}/csv/{split}_segments.csv"


def class_labels_url(region: str = "us") -> str:
    """Return the published URL of the 527-class vocabulary."""
    _reject_unknown_region(region)
    return f"{_BASE_URL.format(region=region)}/csv/class_labels_indices.csv"


def features_url(region: str = "us") -> str:
    """Return the published URL of the VGGish embedding archive."""
    _reject_unknown_region(region)
    return f"{_BASE_URL.format(region=region)}/features/features.tar.gz"


def _reject_unknown_split(split: str) -> None:
    """Raise ValueError if ``split`` is not an AudioSet split."""
    if split not in AUDIOSET_VALID_SPLITS:
        raise ValueError(
            f"AudioSet split {split!r} not recognised; valid splits "
            f"are {list(AUDIOSET_VALID_SPLITS)}."
        )


def _reject_unknown_region(region: str) -> None:
    """Raise ValueError if ``region`` is not one Google serves."""
    if region not in AUDIOSET_REGIONS:
        raise ValueError(
            f"AudioSet region {region!r} not recognised; Google serve "
            f"{list(AUDIOSET_REGIONS)}."
        )


@dataclass(frozen=True)
class SegmentRow:
    """One 10-second segment as the published CSVs list it.

    Attributes
    ----------
    video_id
        The YouTube identifier the segment is cut from.
    start_seconds, end_seconds
        Where the segment sits in that video.
    labels
        Identifiers of every class present, in published order. A
        segment carries one or more.
    """

    video_id: str
    start_seconds: float
    end_seconds: float
    labels: List[str]

    @property
    def key(self) -> Tuple[str, float]:
        """The identifier and start second that together name a row.

        A video contributes more than one segment, so the identifier
        alone collapses rows the publisher keeps apart.
        """
        return (self.video_id, self.start_seconds)


def parse_segments_csv(path: Union[str, Path]) -> List[SegmentRow]:
    """Read a published segment CSV.

    Every field is padded with a space after its comma, which leaves
    the quote that opens the label set one character inside the field.
    ``skipinitialspace`` is what lets the reader see it as a quote, and
    without it the label set arrives split across fields.

    Parameters
    ----------
    path : str or Path
        A ``*_segments.csv`` as published.

    Returns
    -------
    list of SegmentRow
        The data rows, comment lines left out.
    """
    rows: List[SegmentRow] = []
    with open(path, newline="", encoding="utf-8") as handle:
        data = (
            line
            for line in handle
            if line.strip() and not line.startswith(_COMMENT_PREFIX)
        )
        for fields in csv.reader(data, skipinitialspace=True):
            rows.append(_segment_row(fields))
    return rows


def _segment_row(fields: Sequence[str]) -> SegmentRow:
    """Build a row from one parsed CSV line.

    The label set is one quoted field whose commas separate the
    classes, so it arrives whole and is split here.
    """
    if len(fields) != 4:
        raise ValueError(
            "An AudioSet segment row holds a video id, a start "
            f"second, an end second and a label set; got {fields!r}."
        )
    return SegmentRow(
        video_id=fields[0],
        start_seconds=float(fields[1]),
        end_seconds=float(fields[2]),
        labels=[label for label in fields[3].split(",") if label.strip()],
    )


def published_segment_count(path: Union[str, Path]) -> int:
    """Return the segment count a CSV's own header states.

    The count is published only in a comment line, and the website's
    figure disagrees with it. The file is taken as the authority.

    Raises
    ------
    ValueError
        If no comment line carries ``num_ytids``.
    """
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith(_COMMENT_PREFIX):
                break
            counted = _count_from_comment(line)
            if counted is not None:
                return counted
    raise ValueError(
        f"{Path(path).name} carries no {_COUNT_KEY} comment, so the "
        "number of segments it covers is not stated."
    )


def _count_from_comment(line: str) -> Optional[int]:
    """Return the ``num_ytids`` value of a comment line, if it has one."""
    for item in line.lstrip(_COMMENT_PREFIX).split(","):
        name, separator, value = item.partition("=")
        if separator and name.strip() == _COUNT_KEY:
            return int(value.strip())
    return None


def parse_class_labels(path: Union[str, Path]) -> Dict[str, str]:
    """Map each class identifier to its display name.

    Insertion order is the published index order, so the position of a
    key is the class index. Display names carry commas of their own,
    which is why the column is quoted.
    """
    labels: Dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            labels[row["mid"]] = row["display_name"]
    return labels


def format_labels(labels: Sequence[str]) -> str:
    """Join labels for an events column.

    A display name may contain a comma, so the separator is
    :data:`EVENTS_LABEL_SEP`.
    """
    return EVENTS_LABEL_SEP.join(labels)


def embedding_matrix(frames: Sequence[bytes]) -> np.ndarray:
    """Stack one clip's published embeddings into an array.

    Parameters
    ----------
    frames : sequence of bytes
        One frame per second, each :data:`EMBEDDING_WIDTH` quantised
        bytes.

    Returns
    -------
    numpy.ndarray
        Shape ``(len(frames), EMBEDDING_WIDTH)``, dtype ``uint8``.

    Raises
    ------
    ValueError
        If a frame is not the published width. Such a frame is a
        truncated record, and it is not padded.
    """
    for position, frame in enumerate(frames):
        if len(frame) != EMBEDDING_WIDTH:
            raise ValueError(
                f"Embedding frame {position} holds {len(frame)} bytes; "
                f"AudioSet publishes {EMBEDDING_WIDTH} per frame."
            )
    return np.array(
        [np.frombuffer(frame, dtype=np.uint8) for frame in frames],
        dtype=np.uint8,
    ).reshape(len(frames), EMBEDDING_WIDTH)


def require_tensorflow() -> Any:
    """Return the TensorFlow module, or say how to install it.

    The embeddings are published as ``tf.train.SequenceExample``
    records, which no other dependency here reads.

    Raises
    ------
    ImportError
        If TensorFlow is not installed.
    """
    if importlib.util.find_spec("tensorflow") is None:
        raise ImportError(FEATURES_EXTRA_HINT)
    return import_module("tensorflow")


def read_embeddings(
    record_path: Union[str, Path],
) -> Iterator[Tuple[str, np.ndarray, List[int]]]:
    """Yield the embeddings of each clip in a published record file.

    Parameters
    ----------
    record_path : str or Path
        One TensorFlow record file from the published archive.

    Yields
    ------
    tuple
        The video identifier, its ``(frames, 128)`` ``uint8`` array,
        and the class indices labelling it.
    """
    tensorflow = require_tensorflow()
    for serialised in tensorflow.data.TFRecordDataset(str(record_path)):
        example = tensorflow.train.SequenceExample.FromString(
            serialised.numpy()
        )
        yield _embeddings_of_example(example)


def _embeddings_of_example(example: Any) -> Tuple[str, np.ndarray, List[int]]:
    """Pull the identifier, embeddings and labels out of one record."""
    context = example.context.feature
    video_id = context["video_id"].bytes_list.value[0].decode("utf-8")
    labels = list(context["labels"].int64_list.value)
    frames = [
        frame.bytes_list.value[0]
        for frame in example.feature_lists.feature_list[
            "audio_embedding"
        ].feature
    ]
    return video_id, embedding_matrix(frames), labels


def segment_ref(row: SegmentRow) -> str:
    """Where a segment is in the source, as its events row names it.

    AudioSet publishes no files: a segment is a YouTube identifier and
    the seconds it spans, and that is what names it both in the events
    file and in a request to leave it out.
    """
    return f"{row.video_id}@{row.start_seconds}-{row.end_seconds}"


def select_segments(
    rows: Sequence[SegmentRow],
    categories: Optional[Sequence[str]] = None,
    files_per_category: Optional[int] = None,
    sample_fraction: Optional[float] = None,
    exclude: Iterable[str] = (),
) -> List[SegmentRow]:
    """Choose which segments to list, capping per class.

    A segment carries one or more labels, so it counts towards the
    quota of every class it is labelled with that has one. With
    ``categories`` given, only those classes have quotas: a class
    that only co-occurs with them is neither capped nor checked for
    a shortfall. With no categories given, every class has one. A
    segment refused because one of its classes is full does not
    consume any other class's quota.

    Parameters
    ----------
    rows : sequence of SegmentRow
        Rows as published.
    categories : sequence of str, optional
        Class identifiers to keep. A segment is kept when it carries
        at least one of them, and keeps its whole label set.
    files_per_category : int, optional
        The most segments taken for each class with a quota; such a
        class holding fewer raises. A segment is skipped once any of
        its classes with a quota has its number, so a class can end
        with fewer.
    sample_fraction : float, optional
        Share of each class to keep, as a fraction. The share is
        taken of the segments carrying that label once the other
        filters have been applied.
    exclude : iterable of str, optional
        Segment references to leave out, in the form
        :func:`segment_ref` writes. They are dropped before the
        quotas are worked out, so a class short of its quota by an
        excluded segment fills it from the ones that remain.

    Returns
    -------
    list of SegmentRow
        The chosen rows, in published order.
    """
    wanted = set(categories) if categories else None
    excluded = set(exclude)
    eligible = [
        row
        for row in rows
        if (wanted is None or wanted.intersection(row.labels))
        and segment_ref(row) not in excluded
    ]
    quotas = _label_quotas(
        eligible, files_per_category, sample_fraction, wanted
    )
    return _within_quotas(eligible, quotas)


def _within_quotas(
    rows: Sequence[SegmentRow], quotas: Dict[str, int]
) -> List[SegmentRow]:
    """The rows taken in order while their classes are below quota.

    A taken row is counted once for each of its labels.
    """
    counts: Dict[str, int] = {}
    kept: List[SegmentRow] = []
    for row in rows:
        if _is_capped(row, counts, quotas):
            continue
        kept.append(row)
        for label in row.labels:
            counts[label] = counts.get(label, 0) + 1
    return kept


def _label_quotas(
    rows: Sequence[SegmentRow],
    files_per_category: Optional[int],
    sample_fraction: Optional[float],
    wanted: Optional[set] = None,
) -> Dict[str, int]:
    """How many segments each class may contribute.

    Only the classes in ``wanted`` get a quota, or every class when
    ``wanted`` is None. A class's population is the number of rows
    carrying its label, so a share is taken of what that class
    actually holds. With neither a count nor a share the quota is the
    population itself, and nothing is capped.

    Raises
    ------
    ValueError
        See :func:`~dnndatasets.base.per_category_quota`.
    """
    populations: Dict[str, int] = {}
    for row in rows:
        for label in row.labels:
            if wanted is None or label in wanted:
                populations[label] = populations.get(label, 0) + 1
    return {
        label: per_category_quota(count, files_per_category, sample_fraction)
        for label, count in populations.items()
    }


def _is_capped(
    row: SegmentRow,
    counts: Dict[str, int],
    quotas: Dict[str, int],
) -> bool:
    """Whether any class of ``row`` with a quota has already met it.

    A class without a quota caps nothing.
    """
    return any(
        counts.get(label, 0) >= quotas[label]
        for label in row.labels
        if label in quotas
    )


def write_audioset_sourcedata(
    dataset_dir: Union[str, Path],
    segments: Dict[str, Path],
    class_labels: Union[str, Path],
    ontology: Union[str, Path],
) -> Path:
    """Copy the published files into a dataset, with their licences.

    Parameters
    ----------
    dataset_dir : str or Path
        Root of the dataset being written.
    segments : dict
        Split name mapped to the segment CSV fetched for it.
    class_labels : str or Path
        The fetched class vocabulary.
    ontology : str or Path
        The fetched ontology, copied verbatim. It is redistributed
        under its own licence.

    Returns
    -------
    Path
        The directory the files were written to.
    """
    directory = Path(dataset_dir) / "sourcedata" / _SUBDIRECTORY
    directory.mkdir(parents=True, exist_ok=True)

    for split, path in segments.items():
        shutil.copyfile(path, directory / f"{split}_segments.csv")
    shutil.copyfile(class_labels, directory / "class_labels_indices.csv")
    shutil.copyfile(ontology, directory / "ontology.json")

    (directory / "LICENSE").write_text(_licence_text(), encoding="utf-8")
    (directory / "README.txt").write_text(
        _provenance_text(segments), encoding="utf-8"
    )
    return directory


def _licence_text() -> str:
    """The terms of each published file, which are not the same."""
    return (
        "AudioSet is made available by Google Inc. under a Creative "
        "Commons Attribution 4.0 International (CC BY 4.0) licence. "
        "This covers the segment CSVs, the class vocabulary and the "
        "published VGGish embeddings.\n\n"
        "The AudioSet ontology is released separately under a "
        "Creative Commons Attribution-ShareAlike 4.0 International "
        "(CC BY-SA 4.0) licence.\n\n"
        "Neither licence covers the audio. The clips remain the "
        "property of the people who uploaded them to YouTube, and "
        "obtaining them is subject to YouTube's terms.\n\n"
        f"Cite AudioSet as:\n\n{AUDIOSET_CITATION}\n"
    )


def _provenance_text(segments: Dict[str, Path]) -> str:
    """Where each file came from and when it was fetched."""
    listed = "\n".join(
        f"  {split}_segments.csv  <- {csv_url(split)}"
        for split in sorted(segments)
    )
    return (
        "AudioSet publishes no audio. What it publishes is this "
        "index: a row per 10-second segment naming a YouTube "
        "identifier, its start and end second, and the classes "
        "present in it.\n\n"
        f"Retrieved {date.today().isoformat()} from:\n\n"
        f"{listed}\n"
        f"  class_labels_indices.csv  <- {class_labels_url()}\n"
        f"  ontology.json  <- {AUDIOSET_ONTOLOGY_URL}\n\n"
        f"Dataset page: {AUDIOSET_HOMEPAGE}\n"
        f"Ontology repository: {AUDIOSET_ONTOLOGY_HOMEPAGE}\n\n"
        "The 128-dimensional VGGish embeddings Google publish "
        f"alongside the index are fetched from {features_url()} when "
        "a download asks for them, and land in features/ beside this "
        "file.\n\n"
        "See LICENSE for the terms, which differ between the index, "
        "the ontology and the audio.\n"
    )


@dataclass
class AudioSetSubsetConfig(SubsetConfig):
    """Subset configuration for the AudioSet index.

    Attributes
    ----------
    splits
        Which of the published splits to fetch. Default is ``eval``,
        the smallest. ``unbalanced_train`` is a 101 MB CSV of two
        million rows.
    categories
        Class identifiers, as the vocabulary spells them, to keep.
    files_per_category
        The most segments listed for each class, counting only the
        classes in ``categories`` when it is given; such a class
        holding fewer raises. A segment is skipped once any of its
        counted classes has its number, so a class can end with
        fewer.
    include_features
        Whether to fetch the 2.6 GB archive of published embeddings.
    region
        Which of Google's three regions to read from.
    """

    splits: List[str] = field(default_factory=lambda: ["eval"])
    files_per_category: Optional[int] = None
    include_features: bool = False
    region: str = "us"

    def __post_init__(self) -> None:
        """Check that at least one split is named, and that every split and
        the region are known.

        A singular ``split`` given with the default ``splits`` is read
        as the one-element ``splits``.
        """
        if self.split is not None and list(self.splits or ()) == ["eval"]:
            self.splits = None
        super().__post_init__()
        if not self.splits:
            raise ValueError(
                "AudioSetSubsetConfig requires at least one split; got "
                f"an empty list. Valid splits: "
                f"{list(AUDIOSET_VALID_SPLITS)}."
            )
        for split in self.splits:
            _reject_unknown_split(split)
        _reject_unknown_region(self.region)

    def to_suffix(self, include_split: bool = True) -> str:
        """The directory-name fragment for this selection.

        Carries ``split-`` naming the splits in the order requested
        when they are not ``eval`` alone, ``cat-`` naming the
        categories, ``fpc-`` and ``frac-`` when a count or fraction was
        asked for, and ``feat`` when the embeddings are fetched. The
        region is not named: each region serves the same corpus.
        """
        parts: List[str] = []
        if list(self.splits) != ["eval"]:
            parts.append(split_entity(self.splits))
        if self.categories:
            parts.append(category_entity(self.categories))
        if self.files_per_category is not None:
            parts.append(f"fpc-{self.files_per_category}")
        if self.sample_fraction is not None:
            parts.append(fraction_entity(self.sample_fraction))
        if self.include_features:
            parts.append("feat")
        return "_".join(parts)


class AudioSetDownloader(BaseDatasetDownloader):
    """Downloader for the AudioSet index Google publish."""

    #: The configuration class this dataset selects by.
    subset_config_class = AudioSetSubsetConfig

    #: What AudioSet calls a stimulus's category.
    category_original_name = "positive_labels"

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
        """The catalogue entry for ``audioset``.

        Declares what the source is and how it may be read: its
        description, homepage, licences, citation, the retrieval modes
        it supports and the splits it publishes.
        """
        return DatasetInfo(
            name="audioset",
            description=(
                "AudioSet: an index of 10-second YouTube segments "
                "labelled with 527 sound classes, published as "
                "segment CSVs, a class vocabulary, an ontology and "
                "128-dimensional VGGish embeddings. Google publish "
                "no audio; the clips stay on YouTube and belong to "
                "their uploaders, so a download writes the index and "
                "leaves obtaining the media to the reader."
            ),
            homepage=AUDIOSET_HOMEPAGE,
            license=AUDIOSET_LICENSE,
            license_id="mixed",
            license_url=AUDIOSET_HOMEPAGE,
            citation=AUDIOSET_CITATION,
            version="v1",
            size_gb=2.7,
            num_classes=AUDIOSET_NUM_CLASSES,
            modality="audio",
            source_urls=(
                csv_url("eval"),
                class_labels_url(),
                AUDIOSET_ONTOLOGY_URL,
            ),
            source_ref_form="segment-reference",
            retrieval_modes=("bulk",),
            tasks=[
                "audio-classification",
                "multi-label-classification",
                "sound-event-recognition",
            ],
            tags=["audio", "youtube", "multi-label", "index"],
            has_predefined_splits=True,
            available_splits=list(AUDIOSET_VALID_SPLITS),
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
        kept = _keep_published_files(
            dataset_dir,
            self._fetch_published_files(dataset_dir, subset_config),
        )
        if subset_config.include_features:
            self._fetch_features(dataset_dir, subset_config.region)

        names = parse_class_labels(kept["class_labels"])
        written = self._write_events(
            dataset_dir, kept["segments"], subset_config, names
        )
        self._write_description(dataset_dir, subset_config)

        return {
            "dataset_dir": str(dataset_dir),
            "num_samples": sum(written.values()),
            "num_segments": sum(written.values()),
            "splits": list(subset_config.splits),
        }

    def _fetch_published_files(
        self,
        dataset_dir: Path,
        subset_config: "AudioSetSubsetConfig",
    ) -> Dict[str, Any]:
        """Fetch the CSVs and the ontology into a scratch directory."""
        scratch = _fetched_dir(dataset_dir)
        scratch.mkdir(parents=True, exist_ok=True)

        segments: Dict[str, Path] = {}
        for split in subset_config.splits:
            target = scratch / f"{split}_segments.csv"
            _fetch(csv_url(split, subset_config.region), target)
            segments[split] = target

        class_labels = scratch / "class_labels_indices.csv"
        _fetch(class_labels_url(subset_config.region), class_labels)

        ontology = scratch / "ontology.json"
        _fetch(AUDIOSET_ONTOLOGY_URL, ontology)

        return {
            "segments": segments,
            "class_labels": class_labels,
            "ontology": ontology,
        }

    def _fetch_features(self, dataset_dir: Path, region: str) -> Path:
        """Fetch the published embedding archive."""
        directory = (
            Path(dataset_dir) / "sourcedata" / _SUBDIRECTORY / "features"
        )
        directory.mkdir(parents=True, exist_ok=True)
        archive = directory / "features.tar.gz"
        _fetch(features_url(region), archive)
        return archive

    def _write_events(
        self,
        dataset_dir: Path,
        segments: Dict[str, Path],
        subset_config: "AudioSetSubsetConfig",
        names: Dict[str, str],
    ) -> Dict[str, int]:
        """List the selected segments, one events file per split."""
        written: Dict[str, int] = {}
        for split, path in segments.items():
            rows = select_segments(
                parse_segments_csv(path),
                categories=subset_config.categories,
                files_per_category=subset_config.files_per_category,
                sample_fraction=subset_config.sample_fraction,
                exclude=self.excluded_item_refs,
            )
            events = [_event_row(row, split, names) for row in rows]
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
        subset_config: "AudioSetSubsetConfig",
    ) -> None:
        """Write ``dataset_description.json`` for the written index."""
        description = create_dataset_description(
            name=self.info.name,
            description=self.info.description,
            authors=[
                "Gemmeke, J. F.",
                "Ellis, D. P. W.",
                "Freedman, D.",
                "Jansen, A.",
                "Lawrence, W.",
                "Moore, R. C.",
                "Plakal, M.",
                "Ritter, M.",
            ],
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
    """The scratch directory the published files are fetched into."""
    return Path(dataset_dir) / "sourcedata" / _SUBDIRECTORY / "_fetched"


def _keep_published_files(
    dataset_dir: Path, fetched: Dict[str, Any]
) -> Dict[str, Any]:
    """Copy the fetched files into the dataset and drop the scratch copy.

    The files are written by :func:`write_audioset_sourcedata`, and
    the ``_fetched`` directory they were fetched into is removed.

    Returns
    -------
    dict
        ``segments``, split name mapped to its segment CSV, and
        ``class_labels``, both at their place under ``sourcedata/``.
    """
    directory = write_audioset_sourcedata(
        dataset_dir,
        segments=fetched["segments"],
        class_labels=fetched["class_labels"],
        ontology=fetched["ontology"],
    )
    shutil.rmtree(_fetched_dir(dataset_dir))
    return {
        "segments": {
            split: directory / f"{split}_segments.csv"
            for split in fetched["segments"]
        },
        "class_labels": directory / "class_labels_indices.csv",
    }


def _fetch(url: str, target: Path) -> None:
    """Fetch ``url`` to ``target``, raising when it cannot be had."""
    if target.is_file():
        return
    if not download_file_with_progress(url, target):
        raise RuntimeError(
            f"Could not fetch {url}. AudioSet is published by Google; "
            "a failure here is a transfer or availability problem; no "
            "access restriction applies."
        )


def _event_row(
    row: SegmentRow,
    split: str,
    names: Dict[str, str],
) -> Dict[str, Any]:
    """Describe one segment as an events row."""
    return {
        "source_ref": segment_ref(row),
        "video_id": row.video_id,
        "start_seconds": row.start_seconds,
        "end_seconds": row.end_seconds,
        "category": format_labels(
            [names.get(label, label) for label in row.labels]
        ),
        "label_ids": format_labels(row.labels),
        "split": split,
    }


def _coerce_subset_config(
    incoming: Optional[SubsetConfig],
) -> AudioSetSubsetConfig:
    """Return an AudioSet configuration for whatever was passed."""
    return coerce_subset_config(incoming, AudioSetSubsetConfig)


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
            "Description": "End of the segment within the video.",
            "LongName": "Segment End",
            "Units": "s",
        },
        "category": {
            "Description": (
                "Display names of every class present, separated by "
                f"{EVENTS_LABEL_SEP!r}. A display name may contain a "
                "comma, which is why it is not the separator."
            ),
            "LongName": "Sound Classes",
        },
        "label_ids": {
            "Description": (
                "Class identifiers matching category, in the same " "order."
            ),
            "LongName": "Class Identifiers",
        },
        "split": {
            "Description": "Published split the segment belongs to.",
            "LongName": "Dataset Split",
        },
    }
