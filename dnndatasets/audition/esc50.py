"""ESC-50 dataset downloader (Piczak 2015).

ESC-50 is a labeled collection of 2000 environmental audio recordings
suitable for benchmarking sound classification methods. It contains
50 classes with 40 clips each (5 seconds, 44.1 kHz, single channel).
The official 5-fold cross-validation scheme is exposed via the
``folds`` field on ``Esc50SubsetConfig``.

Source: https://github.com/karolpiczak/ESC-50
Hugging Face mirror: https://huggingface.co/datasets/ashraq/esc50
"""

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import soundfile as sf

from ..base import (
    BaseDatasetDownloader,
    DatasetInfo,
    DownloadConfig,
    SubsetConfig,
    category_count,
    coerce_subset_config,
    require_matching_count,
)
from ..bids import (
    create_bids_structure,
    create_dataset_description,
    create_events_files,
    write_dataset_description,
)
from ..naming import entity_value
from ..provenance import generated_by, subset_info
from ..sources import source_version

ESC50_HF_ID = "ashraq/esc50"
ESC50_NUM_FOLDS = 5
ESC50_NUM_CATEGORIES = 50
ESC50_NUM_SAMPLES = 2000
ESC50_SAMPLE_RATE = 44100
ESC50_DURATION_S = 5.0


@dataclass
class Esc50SubsetConfig(SubsetConfig):
    """Subset configuration for ESC-50.

    Attributes
    ----------
    folds
        Which of the 5 official cross-validation folds to download.
        Default is all five.
    num_categories
        Optional cap on how many of the 50 categories to keep.
    categories
        The ESC-50 categories to keep, by name; a name the source does
        not hold raises. Given beside ``num_categories``, the two must
        agree.
    files_per_category
        The number of clips taken from each category in each fold;
        a category holding fewer raises.
    random_seed
        Seed for reproducible category sampling when ``num_categories``
        is set.
    """

    folds: List[int] = field(
        default_factory=lambda: list(range(1, ESC50_NUM_FOLDS + 1))
    )
    num_categories: Optional[int] = None
    files_per_category: Optional[int] = None
    random_seed: Optional[int] = None

    def __post_init__(self) -> None:
        """Check the folds and the categories named.

        Raises
        ------
        ValueError
            If a fold lies outside 1 to the number of folds,
            ``categories`` is an empty list, or ``num_categories``
            disagrees with the categories named.
        """
        super().__post_init__()
        if self.categories is not None and not self.categories:
            raise ValueError(
                "categories names no category; leave it unset to keep "
                "all of them."
            )
        require_matching_count(
            self.num_categories,
            None if self.categories is None else len(self.categories),
            "categories",
        )
        for fold in self.folds:
            if fold < 1 or fold > ESC50_NUM_FOLDS:
                raise ValueError(
                    f"ESC-50 folds must be in 1..{ESC50_NUM_FOLDS}; "
                    f"got {fold}."
                )

    def to_suffix(self, include_split: bool = True) -> str:
        """The directory-name fragment for this selection.

        Carries ``fold-`` only when the folds are not all five, then
        ``cat-`` naming the categories, or counting them when a count
        was asked for, and ``fpc-`` when a file count was asked for.
        """
        parts: List[str] = []
        if list(self.folds) != list(range(1, ESC50_NUM_FOLDS + 1)):
            joined = "".join(str(f) for f in sorted(self.folds))
            parts.append(f"fold-{joined}")
        if self.categories:
            parts.append(_named_categories_part(self.categories))
        elif self.num_categories is not None:
            parts.append(f"cat-{self.num_categories}")
        if self.files_per_category is not None:
            parts.append(f"fpc-{self.files_per_category}")
        return "_".join(parts)


class Esc50Downloader(BaseDatasetDownloader):
    """Downloader for ESC-50 via the Hugging Face mirror."""

    #: The configuration class this dataset selects by.
    subset_config_class = Esc50SubsetConfig

    def __init__(
        self,
        config: Optional[DownloadConfig] = None,
        **kwargs: Any,
    ) -> None:
        """Set up the downloader; keywords beyond ``config`` are ignored."""
        super().__init__(config=config)

    @property
    def info(self) -> DatasetInfo:
        """The catalogue entry for ``esc50``.

        Declares what the source is and how it may be read:
        its description, homepage, licence, citation, the
        retrieval modes it supports and the splits it
        publishes. Read by the registry and by the record
        written beside every constructed dataset.
        """
        return DatasetInfo(
            name="esc50",
            description=(
                "ESC-50: a labeled set of 2000 environmental audio "
                "recordings (50 classes, 40 clips per class, 5 s at "
                "44.1 kHz mono) for sound-event classification."
            ),
            homepage="https://github.com/karolpiczak/ESC-50",
            license="CC BY-NC-SA 4.0",
            license_id="CC-BY-NC-SA-4.0",
            citation=(
                "Piczak, K. J. (2015). ESC: Dataset for environmental "
                "sound classification. ACM MM'15, 1015-1018. "
                "https://doi.org/10.1145/2733373.2806390"
            ),
            version="2.0.0",
            size_gb=0.6,
            num_samples=ESC50_NUM_SAMPLES,
            num_classes=ESC50_NUM_CATEGORIES,
            modality="audio",
            repo_id=ESC50_HF_ID,
            source_urls=("https://huggingface.co/datasets/ashraq/esc50",),
            source_ref_form="published-filename",
            retrieval_modes=("bulk",),
            tasks=["audio-classification", "sound-event-recognition"],
            tags=["audio", "environmental", "benchmark"],
            # The five cross-validation folds the source publishes,
            # named as the events files of a constructed set name them.
            has_predefined_splits=True,
            available_splits=[
                f"fold-{fold}" for fold in range(1, ESC50_NUM_FOLDS + 1)
            ],
        )

    def _describe_and_record(
        self,
        dataset_dir,
        events_per_fold,
    ):
        """Write the description and the events files."""
        desc = create_dataset_description(
            name=self.info.name,
            description=self.info.description,
            authors=["Piczak, K. J."],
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
            **source_version(ESC50_HF_ID, self.source_revision),
        )
        write_dataset_description(dataset_dir, desc)

        metadata = _esc50_events_metadata()
        for fold, rows in events_per_fold.items():
            if not rows:
                continue
            rows.sort(key=lambda r: (r["category"], r["stim_id"]))
            create_events_files(
                dataset_dir=dataset_dir,
                split=f"fold-{fold}",
                events_data=rows,
                metadata=metadata,
            )

    def download(
        self,
        output_dir: Optional[str] = None,
        config: Optional[DownloadConfig] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Retrieve the selected stimuli and write the dataset.

        Returns the result dictionary, which carries ``dataset_dir`` and
        this dataset's own counts. The wrapper installed by
        ``BaseDatasetDownloader.__init_subclass__`` adds ``num_stimuli``,
        the README, the citation material and, on request, version
        control, so a subclass is responsible only for the retrieval.
        """
        from datasets import Audio, load_dataset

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

        structure = create_bids_structure(dataset_dir, create_stimuli_dir=True)
        stimuli_dir = structure["stimuli"]

        ds = load_dataset(
            ESC50_HF_ID,
            split="train",
            revision=self.source_revision,
        )
        ds = ds.cast_column("audio", Audio(decode=False))

        events_per_fold = _write_stimuli(
            ds, subset_config, stimuli_dir, dataset_dir
        )

        self._describe_and_record(
            dataset_dir,
            events_per_fold,
        )

        result: Dict[str, Any] = {
            "dataset_dir": str(dataset_dir),
            "num_samples": sum(len(rows) for rows in events_per_fold.values()),
            "folds": list(subset_config.folds),
        }
        return result


def _write_stimuli(
    ds: Any,
    subset_config: Esc50SubsetConfig,
    stimuli_dir: Path,
    dataset_dir: Path,
) -> Dict[int, List[Dict[str, Any]]]:
    """Write the selected clips and return their events rows per fold.

    Parameters
    ----------
    ds : datasets.Dataset
        The ESC-50 source, with undecoded audio.
    subset_config : Esc50SubsetConfig
        Folds, categories and per-category file count to select.
    stimuli_dir : Path
        Directory the clips are written under.
    dataset_dir : Path
        Dataset root, against which ``stim_file`` is relative.

    Returns
    -------
    Dict[int, List[Dict[str, Any]]]
        Events rows of each requested fold.
    """
    events_per_fold: Dict[int, List[Dict[str, Any]]] = {
        fold: [] for fold in subset_config.folds
    }
    selected_categories = _select_categories(ds, subset_config)
    files_per_cat: Dict[int, Dict[str, int]] = {
        fold: {} for fold in subset_config.folds
    }

    for sample in ds:
        fold = int(sample["fold"])
        if fold not in events_per_fold:
            continue
        category = sample["category"]
        if not _admit_sample(
            category, files_per_cat[fold], selected_categories, subset_config
        ):
            continue
        events_per_fold[fold].append(
            _write_sample(sample, fold, category, stimuli_dir, dataset_dir)
        )
    _reject_short_folds(files_per_cat, selected_categories, subset_config)
    return events_per_fold


def _reject_short_folds(
    files_per_cat: Dict[int, Dict[str, int]],
    selected_categories: Optional[Any],
    subset_config: Esc50SubsetConfig,
) -> None:
    """Refuse a fold that holds fewer clips of a category than asked.

    Raises
    ------
    ValueError
        If ``files_per_category`` is given and a selected category
        contributed fewer clips to a requested fold, naming the fold,
        the category and the clips it holds.
    """
    wanted = subset_config.files_per_category
    if wanted is None:
        return
    for fold, counts in files_per_cat.items():
        categories = (
            counts if selected_categories is None else selected_categories
        )
        for category in sorted(categories):
            held = counts.get(category, 0)
            if held < wanted:
                raise ValueError(
                    f"files_per_category asks for {wanted} clips of "
                    f"{category!r} in fold {fold}, which holds {held}."
                )


def _admit_sample(
    category: str,
    counts: Dict[str, int],
    selected_categories: Optional[Any],
    subset_config: Esc50SubsetConfig,
) -> bool:
    """Return whether a clip is selected, counting it when it is.

    Parameters
    ----------
    category : str
        The clip's category.
    counts : Dict[str, int]
        Clips admitted so far per category in the clip's fold, updated
        in place.
    selected_categories : collection of str or None
        Categories to keep, or None for all.
    subset_config : Esc50SubsetConfig
        Supplies the per-category file count.

    Returns
    -------
    bool
        True when the category is selected and its count is not yet
        reached.
    """
    if selected_categories is not None and category not in selected_categories:
        return False
    if subset_config.files_per_category is not None and (
        counts.get(category, 0) >= subset_config.files_per_category
    ):
        return False
    counts[category] = counts.get(category, 0) + 1
    return True


def _write_sample(
    sample: Dict[str, Any],
    fold: int,
    category: str,
    stimuli_dir: Path,
    dataset_dir: Path,
) -> Dict[str, Any]:
    """Write one clip as 16-bit PCM and return its events row.

    Parameters
    ----------
    sample : dict
        One ESC-50 row, with undecoded audio.
    fold : int
        The clip's fold.
    category : str
        The clip's category.
    stimuli_dir : Path
        Directory the clip is written under.
    dataset_dir : Path
        Dataset root, against which ``stim_file`` is relative.

    Returns
    -------
    dict
        The clip's events row.
    """
    target = int(sample["target"])
    stim_filename = _resolve_filename(sample)
    # Under the fold, which is what this dataset's events
    # files are named for, so the layout matches the other
    # modalities' stimuli/<split>/<class>/.
    stim_path = stimuli_dir / f"fold-{fold}" / category
    stim_path = stim_path / stim_filename
    stim_path.parent.mkdir(parents=True, exist_ok=True)
    audio_array, audio_sr = _decode_audio(sample["audio"])
    sf.write(str(stim_path), audio_array, audio_sr, subtype="PCM_16")

    duration_s = len(audio_array) / float(audio_sr)
    return {
        "stim_id": Path(stim_filename).stem,
        "filename": stim_filename,
        "source_ref": stim_filename,
        "category": category,
        "target": target,
        "fold": fold,
        "duration_s": round(duration_s, 4),
        "sample_rate": audio_sr,
        "channels": _audio_channels(audio_array),
        "stim_file": str(stim_path.relative_to(dataset_dir)),
    }


def _coerce_subset_config(
    incoming: Optional[SubsetConfig],
) -> Esc50SubsetConfig:
    """Return an ESC-50 configuration for whatever was passed.

    Every field ESC-50 declares and the caller gave is carried over.

    Raises
    ------
    TypeError
        If ``incoming`` holds a value for a field ESC-50 does not
        read.
    """
    return coerce_subset_config(incoming, Esc50SubsetConfig)


def _decode_audio(audio_field: Dict[str, Any]) -> tuple:
    """Decode an audio field from its bytes or its path.

    Returns
    -------
    tuple
        The samples as float32 and the sample rate.
    """
    if "bytes" in audio_field and audio_field["bytes"] is not None:
        array, sr = sf.read(io.BytesIO(audio_field["bytes"]), dtype="float32")
    elif "path" in audio_field and audio_field["path"]:
        array, sr = sf.read(audio_field["path"], dtype="float32")
    else:
        raise ValueError("ESC-50 audio field has neither 'bytes' nor 'path'.")
    return array, int(sr)


def _resolve_filename(sample: Dict[str, Any]) -> str:
    """Return a sample's file name, from ``filename`` or the audio path."""
    if "filename" in sample and sample["filename"]:
        return str(sample["filename"])
    audio_field = sample.get("audio") or {}
    path = audio_field.get("path")
    if path:
        return Path(path).name
    raise ValueError(
        "ESC-50 sample is missing both 'filename' and 'audio.path'."
    )


def _select_categories(
    dataset: Any,
    subset_config: Esc50SubsetConfig,
) -> Optional[set]:
    """Return the categories the request selects, or None for all.

    Named categories are checked against those the source holds.
    Counted ones are taken in order of first appearance, shuffled
    first when ``random_seed`` is set.

    Raises
    ------
    ValueError
        If a named category is not one the source holds, naming it,
        or ``num_categories`` is below one or above the categories the
        source holds.
    """
    if subset_config.categories is not None:
        return _held_categories(dataset, subset_config.categories)
    if subset_config.num_categories is None:
        return None
    all_categories = _source_categories(dataset)
    if subset_config.random_seed is not None:
        import random

        rng = random.Random(subset_config.random_seed)
        rng.shuffle(all_categories)
    count = category_count(
        subset_config.num_categories,
        len(all_categories),
        len(all_categories),
    )
    return set(all_categories[:count])


def _source_categories(dataset: Any) -> List[str]:
    """The categories the source holds, in order of first appearance."""
    return list(dict.fromkeys(sample["category"] for sample in dataset))


def _held_categories(dataset: Any, names: List[str]) -> set:
    """Return the named categories, each checked against the source.

    Raises
    ------
    ValueError
        If a name is not a category the source holds, naming it.
    """
    held = _source_categories(dataset)
    unknown = sorted(set(names) - set(held))
    if unknown:
        raise ValueError(
            f"{unknown} are not ESC-50 categories; the source holds "
            f"{sorted(held)}"
        )
    return set(names)


def _named_categories_part(categories: List[str]) -> str:
    """The ``cat-`` part naming up to three categories.

    Any past the third are counted.
    """
    named = "+".join(entity_value(name) for name in categories[:3])
    if len(categories) > 3:
        named += f"+{len(categories) - 3}more"
    return f"cat-{named}"


def _audio_channels(audio_array: Any) -> int:
    """Return the number of channels of an audio array."""
    shape = getattr(audio_array, "shape", None)
    if shape is None or len(shape) == 1:
        return 1
    return int(shape[1])


def _esc50_events_metadata() -> Dict[str, Dict[str, str]]:
    """Return the description of each ESC-50 events column."""
    return {
        "source_ref": {
            "Description": (
                "Where this item is in the source, in the form this "
                "dataset's source_ref_form names"
            ),
            "LongName": "Source Reference",
        },
        "stim_id": {
            "Description": "Unique identifier for the audio clip.",
            "LongName": "Stimulus Identifier",
        },
        "filename": {
            "Description": "Audio filename within the category folder.",
            "LongName": "Audio Filename",
        },
        "category": {
            "Description": "ESC-50 category label.",
            "LongName": "Sound Category",
        },
        "target": {
            "Description": (
                "Numeric target id (0-49) corresponding to the category."
            ),
            "LongName": "Target Class Index",
        },
        "fold": {
            "Description": "Cross-validation fold (1-5).",
            "LongName": "ESC-50 Fold",
        },
        "duration_s": {
            "Description": "Clip duration in seconds.",
            "LongName": "Duration",
        },
        "sample_rate": {
            "Description": "Sample rate in Hz.",
            "LongName": "Sample Rate",
        },
        "channels": {
            "Description": "Number of audio channels.",
            "LongName": "Channels",
        },
        "stim_file": {
            "Description": (
                "Relative path to the audio file from dataset root."
            ),
            "LongName": "Stimulus File Path",
        },
    }
