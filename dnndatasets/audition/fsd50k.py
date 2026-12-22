"""FSD50K dataset downloader.

FSD50K (Fonseca et al., 2022) is an open dataset of 51,197 Freesound
clips totalling 108.3 hours, labelled with 200 classes drawn from the
AudioSet ontology. Each clip carries one or more labels, so the dataset
poses a multi-label sound event classification problem.

Audio and ground truth come from the canonical Zenodo record. The
Hugging Face mirrors are not used: they carry the audio without the
sound-event annotations.

Source: https://zenodo.org/records/4060432
"""

import csv
import shutil
import subprocess
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import soundfile as sf

from ..base import (
    BaseDatasetDownloader,
    DatasetInfo,
    DownloadConfig,
    SubsetConfig,
    category_count,
    coerce_subset_config,
)
from ..bids import (
    create_bids_structure,
    create_dataset_description,
    create_events_files,
    write_dataset_description,
)
from ..utils import download_file_with_progress
from ..events import CATEGORY_SEPARATOR
from ..naming import split_entity
from ..provenance import generated_by, subset_info

FSD50K_ZENODO_BASE = "https://zenodo.org/records/4060432/files"
FSD50K_GROUND_TRUTH_URL = f"{FSD50K_ZENODO_BASE}/FSD50K.ground_truth.zip"
FSD50K_HOMEPAGE = "https://zenodo.org/records/4060432"
FSD50K_NUM_SAMPLES = 51197
FSD50K_NUM_CLASSES = 200
FSD50K_SAMPLE_RATE = 44100
FSD50K_SPLITS = ("dev", "eval")

# The dev audio is a split archive: the .z01-.z05 parts hold the data
# and the .zip holds the central directory. zipfile cannot read that
# layout, so the parts are merged with `zip -s 0` first.
FSD50K_AUDIO_PARTS: Dict[str, tuple] = {
    "dev": (
        "FSD50K.dev_audio.z01",
        "FSD50K.dev_audio.z02",
        "FSD50K.dev_audio.z03",
        "FSD50K.dev_audio.z04",
        "FSD50K.dev_audio.z05",
        "FSD50K.dev_audio.zip",
    ),
    "eval": (
        "FSD50K.eval_audio.z01",
        "FSD50K.eval_audio.zip",
    ),
}

# MD5 sums as published on the Zenodo record, one per file fetched.
# A part that does not match is discarded, so a corrupted transfer
# cannot reach `zip -s 0`.
FSD50K_CHECKSUMS: Dict[str, str] = {
    "FSD50K.ground_truth.zip": "ca27382c195e37d2269c4c866dd73485",
    "FSD50K.dev_audio.z01": "faa7cf4cc076fc34a44a479a5ed862a3",
    "FSD50K.dev_audio.z02": "8f9b66153e68571164fb1315d00bc7bc",
    "FSD50K.dev_audio.z03": "1196ef47d267a993d30fa98af54b7159",
    "FSD50K.dev_audio.z04": "d088ac4e11ba53daf9f7574c11cccac9",
    "FSD50K.dev_audio.z05": "81356521aa159accd3c35de22da28c7f",
    "FSD50K.dev_audio.zip": "c480d119b8f7a7e32fdb58f3ea4d6c5a",
    "FSD50K.eval_audio.z01": "3090670eaeecc013ca1ff84fe4442aeb",
    "FSD50K.eval_audio.zip": "6fa47636c3a3ad5c7dfeba99f2637982",
}

# deepfunc.api.BidsAudioDataset splits a multi_label events column on
# this character. FSD50K's ground truth separates labels with commas.
_EVENTS_LABEL_SEP = CATEGORY_SEPARATOR


@dataclass
class Fsd50kSubsetConfig(SubsetConfig):
    """Subset configuration for FSD50K.

    Attributes
    ----------
    splits
        Which official splits to download. Default is both.
    num_categories
        Optional cap on how many of the 200 categories to keep. A clip
        is kept when at least one of its labels is in the kept set, and
        keeps its full label set, including labels outside the kept
        categories.
    files_per_category
        The number of clips taken for each category across the
        requested splits. A clip counts toward every category it
        carries, so a category can label more; a category labelling
        fewer raises.
    random_seed
        Seed for reproducible category sampling.

    ``categories``, inherited from :class:`SubsetConfig`, is refused:
    FSD50K selects its categories by count.
    """

    splits: List[str] = field(default_factory=lambda: list(FSD50K_SPLITS))
    num_categories: Optional[int] = None
    files_per_category: Optional[int] = None
    random_seed: Optional[int] = None

    def __post_init__(self) -> None:
        """Check that every split is an FSD50K split.

        A singular ``split`` given with the default ``splits`` is read
        as the one-element ``splits``.

        Raises
        ------
        ValueError
            If ``categories`` is given, or a split is not an FSD50K
            split.
        """
        if self.categories is not None:
            raise ValueError(
                f"categories={self.categories!r} was given, and FSD50K "
                f"selects its categories by count alone. Pass "
                f"num_categories to cap how many are kept."
            )
        default = list(FSD50K_SPLITS)
        if self.split is not None and list(self.splits or ()) == default:
            self.splits = None
        super().__post_init__()
        for split in self.splits:
            if split not in FSD50K_SPLITS:
                raise ValueError(
                    f"FSD50K splits must be in {list(FSD50K_SPLITS)}; "
                    f"got {split!r}."
                )

    def to_suffix(self, include_split: bool = True) -> str:
        """The directory-name fragment for this selection.

        Carries ``split-`` naming the splits in the order requested,
        only when they are not FSD50K's full set, then ``cat-`` and
        ``fpc-`` when a count was asked for.
        """
        parts: List[str] = []
        if include_split and list(self.splits) != list(FSD50K_SPLITS):
            parts.append(split_entity(self.splits))
        if self.num_categories is not None:
            parts.append(f"cat-{self.num_categories}")
        if self.files_per_category is not None:
            parts.append(f"fpc-{self.files_per_category}")
        return "_".join(parts)


def _parse_ground_truth(
    csv_path: Union[str, Path], with_split: bool = False
) -> Dict[str, Any]:
    """Read an FSD50K ground-truth CSV into a per-clip mapping.

    The ``labels`` field is comma-separated and quoted. ``dev.csv``
    carries a fourth ``split`` column that ``eval.csv`` does not; pass
    ``with_split=True`` to keep it. Each clip then maps to a dict
    holding its labels and split; without it, each clip maps to its
    label list.
    """
    parsed: Dict[str, Any] = {}
    with open(csv_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            labels = [
                token.strip()
                for token in row["labels"].split(",")
                if token.strip()
            ]
            fname = row["fname"].strip()
            if with_split:
                parsed[fname] = {
                    "labels": labels,
                    "split": row.get("split", "").strip(),
                }
            else:
                parsed[fname] = labels
    return parsed


def _parse_vocabulary(csv_path: Union[str, Path]) -> List[str]:
    """Return the 200 class names in their published index order.

    ``vocabulary.csv`` has no header and three columns: the class
    index, the display name, and the AudioSet mid.
    """
    names: List[tuple] = []
    with open(csv_path, newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if not row:
                continue
            names.append((int(row[0]), row[1].strip()))
    return [name for _, name in sorted(names)]


def _vocabulary_to_label_mapping(vocabulary: List[str]) -> Dict[str, int]:
    """Map each class name to its published index."""
    return {name: index for index, name in enumerate(vocabulary)}


def _labels_to_events_value(labels: List[str]) -> str:
    """Join labels with the separator BidsAudioDataset splits on.

    FSD50K separates labels with commas. The events reader splits on
    a different separator, and a comma left in place reads back as one
    label.
    """
    return _EVENTS_LABEL_SEP.join(labels)


def _merge_split_archive(
    first_part: Union[str, Path], output_zip: Union[str, Path]
) -> Path:
    """Merge a split .z01-.zip archive into one readable zip.

    Python's ``zipfile`` cannot read split archives, so this shells out
    to ``zip -s 0``, the procedure the FSD50K authors document.
    """
    if shutil.which("zip") is None:
        raise RuntimeError(
            "FSD50K's dev audio ships as a split archive "
            "(.z01-.z05 + .zip) which zipfile cannot read. Merging "
            "needs the `zip` command line tool, which was not found "
            "on PATH. Install zip (e.g. `apt install zip`) and retry."
        )
    command = [
        "zip",
        "-s",
        "0",
        str(first_part),
        "--out",
        str(output_zip),
    ]
    completed = subprocess.run(
        command, capture_output=True, text=True, check=False
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Merging {first_part} failed (exit "
            f"{completed.returncode}): {completed.stderr.strip()}"
        )
    return Path(output_zip)


def _probe_wav(path: Path) -> tuple:
    """Return a WAV file's sample rate, frame count and channel count."""
    info = sf.info(str(path))
    return info.samplerate, info.frames, info.channels


def _fsd50k_events_metadata() -> Dict[str, Dict[str, str]]:
    """Return the description of each FSD50K events column."""
    return {
        "source_ref": {
            "Description": (
                "Where this item is in the source, in the form this "
                "dataset's source_ref_form names"
            ),
            "LongName": "Source Reference",
        },
        "stim_id": {
            "Description": "Freesound clip identifier.",
            "LongName": "Stimulus Identifier",
        },
        "category": {
            "Description": (
                "Semicolon-separated AudioSet-ontology class names for "
                "the clip. Clips carry one or more labels."
            ),
            "LongName": "Category",
        },
        "split": {
            "Description": (
                "Upstream partition of the dev set (train / val); "
                "empty for eval clips."
            ),
            "LongName": "Upstream Split",
        },
        "duration_s": {
            "Description": "Clip duration in seconds.",
            "LongName": "Duration",
        },
        "sample_rate": {
            "Description": "Sampling rate in Hz.",
            "LongName": "Sample Rate",
        },
        "channels": {
            "Description": "Number of audio channels.",
            "LongName": "Channels",
        },
        "stim_file": {
            "Description": "Path to the clip, relative to the dataset.",
            "LongName": "Stimulus File",
        },
    }


class Fsd50kDownloader(BaseDatasetDownloader):
    """Download FSD50K into a BIDS-style stimulus dataset."""

    #: The configuration class this dataset selects by.
    subset_config_class = Fsd50kSubsetConfig

    #: What FSD50K calls a stimulus's categories.
    category_original_name = "labels"

    def __init__(self, config: Optional[DownloadConfig] = None) -> None:
        """Set up the downloader with ``config``."""
        super().__init__(config)

    @property
    def info(self) -> DatasetInfo:
        """The catalogue entry for ``fsd50k``.

        Declares what the source is and how it may be read:
        its description, homepage, licence, citation, the
        retrieval modes it supports and the splits it
        publishes. Read by the registry and by the record
        written beside every constructed dataset.
        """
        return DatasetInfo(
            name="fsd50k",
            description=(
                "FSD50K: 51,197 Freesound clips (108.3 hours) labelled "
                "with 200 classes from the AudioSet ontology. A "
                "multi-label sound event dataset: every clip carries "
                "one or more labels, smeared upward through the "
                "ontology hierarchy."
            ),
            homepage=FSD50K_HOMEPAGE,
            license="CC-BY (individual clips CC0/CC-BY/CC-BY-NC/CC-S+)",
            license_id="mixed",
            license_url=("https://zenodo.org/records/4060432"),
            citation=(
                "Fonseca, E., Favory, X., Pons, J., Font, F., & Serra, "
                "X. (2022). FSD50K: An Open Dataset of Human-Labeled "
                "Sound Events. IEEE/ACM TASLP, 30, 829-852."
            ),
            version="1.0",
            size_gb=24.0,
            num_samples=FSD50K_NUM_SAMPLES,
            num_classes=FSD50K_NUM_CLASSES,
            modality="audio",
            source_urls=(FSD50K_GROUND_TRUTH_URL,),
            source_ref_form="published-filename",
            retrieval_modes=("bulk",),
            tasks=[
                "audio-classification",
                "sound-event-recognition",
                "multi-label-classification",
            ],
            tags=["audio", "multi-label", "sound-events", "freesound"],
            has_predefined_splits=True,
            available_splits=list(FSD50K_SPLITS),
        )

    def _write_split_events(
        self,
        audio_archives,
        cache_dir,
        config,
        counts,
        dataset_dir,
        kept_categories,
        stimuli_dir,
        subset_config,
        truth_dir,
        written,
    ):
        """Build every split, check the counts, then write the events.

        Raises
        ------
        ValueError
            If a kept category labels fewer clips than
            ``files_per_category``; no events file is written then.
        """
        built = {
            split: _build_split(
                split=split,
                truth_dir=truth_dir,
                cache_dir=cache_dir,
                config=config,
                audio_archives=audio_archives,
                dataset_dir=dataset_dir,
                stimuli_dir=stimuli_dir,
                kept_categories=kept_categories,
                subset_config=subset_config,
                counts=counts,
            )
            for split in subset_config.splits
        }
        _reject_short_categories(
            counts, kept_categories, subset_config.files_per_category
        )
        for split, events in built.items():
            written[split] = len(events)
            create_events_files(
                dataset_dir=dataset_dir,
                split=split,
                events_data=events,
                metadata=_fsd50k_events_metadata(),
                category_original_name=self.category_original_name,
            )

    def _describe_and_record(
        self,
        dataset_dir,
    ):
        """Record what this dataset is and how it was selected."""
        desc = create_dataset_description(
            name=self.info.name,
            description=self.info.description,
            authors=[
                "Eduardo Fonseca",
                "Xavier Favory",
                "Jordi Pons",
                "Frederic Font",
                "Xavier Serra",
            ],
            license=self.info.stated_license,
            homepage=self.info.homepage,
            citation=self.info.citation,
            version=self.info.version,
            subset_info=(
                subset_info(
                    self.config.subset_config,
                    source_splits=self.source_splits,
                )
                if self.config.subset_config
                else None
            ),
            generated_by=(
                generated_by(self.config.subset_config)
                if self.config.subset_config
                else None
            ),
        )
        write_dataset_description(dataset_dir, desc)

    def download(
        self,
        output_dir: Optional[str] = None,
        config: Optional[DownloadConfig] = None,
        ground_truth_dir: Optional[str] = None,
        audio_archives: Optional[Dict[str, str]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Retrieve the selected stimuli and write the dataset.

        Returns the result dictionary, which carries ``dataset_dir`` and
        this dataset's own counts. The wrapper installed by
        ``BaseDatasetDownloader.__init_subclass__`` adds ``num_stimuli``,
        the README, the citation material and, on request, version
        control, so a subclass is responsible only for the retrieval.
        """
        config = config or self.config
        if config is None:
            raise ValueError("No configuration provided")

        subset_config = _fsd50k_subset_config(config.subset_config)
        dataset_dir = (
            Path(output_dir) if output_dir else Path(self.get_dataset_dir())
        )
        if not output_dir:
            if not self.check_existing_dataset(kwargs.get("force_download")):
                return {"dataset_dir": str(dataset_dir)}

        cache_dir = self.get_cache_dir()
        truth_dir = (
            Path(ground_truth_dir)
            if ground_truth_dir
            else _ensure_ground_truth(cache_dir, config)
        )
        vocabulary = _parse_vocabulary(truth_dir / "vocabulary.csv")

        structure = create_bids_structure(dataset_dir, create_stimuli_dir=True)
        stimuli_dir = structure["stimuli"]

        kept_categories = _select_categories(vocabulary, subset_config)
        counts: Dict[str, int] = {}
        written: Dict[str, int] = {}

        self._write_split_events(
            audio_archives,
            cache_dir,
            config,
            counts,
            dataset_dir,
            kept_categories,
            stimuli_dir,
            subset_config,
            truth_dir,
            written,
        )
        self._describe_and_record(dataset_dir)

        result: Dict[str, Any] = {
            "dataset_dir": str(dataset_dir),
            "num_samples": sum(written.values()),
            "samples_per_split": written,
            "vocabulary": vocabulary,
            "label_mapping": _vocabulary_to_label_mapping(vocabulary),
        }
        return result

    def verify(self, dataset_path: Union[str, Path]) -> bool:
        """Whether ``dataset_path`` holds a dataset this class wrote.

        True when the description is present and at least one events
        file is found anywhere beneath it.
        """
        dataset_path = Path(dataset_path)
        if not (dataset_path / "dataset_description.json").is_file():
            return False
        return any(dataset_path.rglob("events_*.tsv"))


def _fsd50k_subset_config(
    incoming: Optional[SubsetConfig],
) -> Fsd50kSubsetConfig:
    """Return an FSD50K configuration for whatever was passed.

    Every field FSD50K declares and the caller gave is carried over.

    Parameters
    ----------
    incoming : SubsetConfig or None
        The configuration that was passed.

    Returns
    -------
    Fsd50kSubsetConfig
        ``incoming`` when it is one, otherwise a configuration built
        from the fields it holds; the defaults when it is None.

    Raises
    ------
    TypeError
        If ``incoming`` holds a value for a field FSD50K does not
        read.
    """
    return coerce_subset_config(incoming, Fsd50kSubsetConfig)


def _checksum_for(name: str, config: DownloadConfig) -> Optional[str]:
    """Return the published MD5 for a file, honouring the config flag.

    ``DownloadConfig.verify_integrity`` turns the comparison off, which
    returns None and leaves the transfer unverified.
    """
    if not getattr(config, "verify_integrity", True):
        return None
    return FSD50K_CHECKSUMS[name]


def _ensure_ground_truth(cache_dir: Path, config: DownloadConfig) -> Path:
    """Fetch and unpack the 335 KB ground-truth archive."""
    truth_dir = cache_dir / "FSD50K.ground_truth"
    if (truth_dir / "vocabulary.csv").is_file():
        return truth_dir
    archive = cache_dir / "FSD50K.ground_truth.zip"
    if not archive.is_file():
        ok = download_file_with_progress(
            url=FSD50K_GROUND_TRUTH_URL,
            filepath=archive,
            timeout=getattr(config, "timeout", 300),
            chunk_size=getattr(config, "chunk_size", 8192),
            show_progress=getattr(config, "show_progress", True),
            max_retries=getattr(config, "max_retries", 3),
            expected_hash=_checksum_for("FSD50K.ground_truth.zip", config),
        )
        if not ok or not archive.is_file():
            raise FileNotFoundError(
                f"Failed to download the FSD50K ground truth from "
                f"{FSD50K_GROUND_TRUTH_URL}. Provide an unpacked copy "
                f"via the 'ground_truth_dir' argument to .download() "
                f"if the source server is unreachable."
            )
    cache_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(cache_dir)
    if not (truth_dir / "vocabulary.csv").is_file():
        raise FileNotFoundError(
            f"{archive} did not contain FSD50K.ground_truth/"
            f"vocabulary.csv."
        )
    return truth_dir


def _ensure_audio(
    split: str,
    cache_dir: Path,
    config: DownloadConfig,
    audio_archives: Optional[Dict[str, str]],
) -> Path:
    """Return a directory holding the split's extracted .wav files."""
    unpack_dir = cache_dir / f"FSD50K.{split}_audio"
    if unpack_dir.is_dir() and any(unpack_dir.rglob("*.wav")):
        return unpack_dir

    if audio_archives and split in audio_archives:
        merged = Path(audio_archives[split])
    else:
        parts = FSD50K_AUDIO_PARTS[split]
        for part in parts:
            target = cache_dir / part
            if target.is_file():
                continue
            ok = download_file_with_progress(
                url=f"{FSD50K_ZENODO_BASE}/{part}",
                filepath=target,
                timeout=getattr(config, "timeout", 300),
                chunk_size=getattr(config, "chunk_size", 8192),
                show_progress=getattr(config, "show_progress", True),
                max_retries=getattr(config, "max_retries", 3),
                expected_hash=_checksum_for(part, config),
            )
            if not ok or not target.is_file():
                raise FileNotFoundError(
                    f"Failed to download {part} from "
                    f"{FSD50K_ZENODO_BASE}. Provide merged archives "
                    f"via the 'audio_archives' argument to "
                    f".download() if the source server is unreachable."
                )
        merged = _merge_split_archive(
            cache_dir / parts[-1], cache_dir / f"{split}_unsplit.zip"
        )

    unpack_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(merged) as zf:
        zf.extractall(unpack_dir)
    return unpack_dir


def _select_categories(
    vocabulary: List[str], subset_config: Fsd50kSubsetConfig
) -> Optional[set]:
    """Return the category names to keep, or None to keep all.

    Raises
    ------
    ValueError
        If ``num_categories`` is below one or above the categories the
        vocabulary holds.
    """
    if subset_config.num_categories is None:
        return None
    count = category_count(
        subset_config.num_categories, len(vocabulary), len(vocabulary)
    )
    import random

    rng = random.Random(subset_config.random_seed)
    return set(rng.sample(vocabulary, count))


def _build_split(
    split: str,
    truth_dir: Path,
    cache_dir: Path,
    config: DownloadConfig,
    audio_archives: Optional[Dict[str, str]],
    dataset_dir: Path,
    stimuli_dir: Path,
    kept_categories: Optional[set],
    subset_config: Fsd50kSubsetConfig,
    counts: Dict[str, int],
) -> List[Dict[str, Any]]:
    """Copy one split's clips into the dataset and build its events."""
    truth = _parse_ground_truth(
        truth_dir / f"{split}.csv", with_split=(split == "dev")
    )
    audio_dir = _ensure_audio(split, cache_dir, config, audio_archives)
    events: List[Dict[str, Any]] = []

    for wav in sorted(audio_dir.rglob("*.wav")):
        entry = truth.get(wav.stem)
        if entry is None:
            continue
        labels = entry["labels"] if split == "dev" else entry
        if kept_categories is not None and not (
            kept_categories.intersection(labels)
        ):
            continue
        if not _within_file_cap(
            labels, subset_config, counts, kept_categories
        ):
            continue

        target_path = stimuli_dir / split / wav.name
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(wav, target_path)
        sample_rate, n_frames, channels = _probe_wav(target_path)
        events.append(
            {
                "stim_id": wav.stem,
                "filename": wav.name,
                "source_ref": wav.name,
                "category": _labels_to_events_value(labels),
                "split": entry["split"] if split == "dev" else "",
                "duration_s": round(n_frames / float(sample_rate), 4),
                "sample_rate": sample_rate,
                "channels": channels,
                "stim_file": str(target_path.relative_to(dataset_dir)),
            }
        )

    events.sort(key=lambda row: row["stim_id"])
    return events


def _reject_short_categories(
    counts: Dict[str, int],
    kept_categories: Optional[set],
    wanted: Optional[int],
) -> None:
    """Refuse a category labelling fewer clips than ``wanted``.

    A clip counts for each of its labels. With no categories kept by
    name, every category that labels a written clip is checked.

    Raises
    ------
    ValueError
        If ``wanted`` is given and a category labels fewer written
        clips, naming the category and the clips it labels.
    """
    if wanted is None:
        return
    categories = counts if kept_categories is None else kept_categories
    short = {
        category: counts.get(category, 0)
        for category in sorted(categories)
        if counts.get(category, 0) < wanted
    }
    if short:
        raise ValueError(
            f"files_per_category asks for {wanted} clips of each "
            f"category, and these label fewer in the requested splits: "
            f"{short}"
        )


def _within_file_cap(
    labels: List[str],
    subset_config: Fsd50kSubsetConfig,
    counts: Dict[str, int],
    kept_categories: Optional[set] = None,
) -> bool:
    """Apply files_per_category to one clip, counting it if admitted.

    With ``kept_categories`` given, only the clip's kept labels count:
    the clip is admitted while at least one of them is below the cap,
    and is then counted once for each of them. A kept category so ends
    with more than the cap only through clips it shares with another
    kept category. With no categories kept, every label of the clip
    counts the same way. Nothing is counted when no cap is set.
    """
    cap = subset_config.files_per_category
    if cap is None:
        return True
    counted = (
        list(labels)
        if kept_categories is None
        else [label for label in labels if label in kept_categories]
    )
    if all(counts.get(label, 0) >= cap for label in counted):
        return False
    for label in counted:
        counts[label] = counts.get(label, 0) + 1
    return True
