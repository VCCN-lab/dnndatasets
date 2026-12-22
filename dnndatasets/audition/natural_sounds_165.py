"""Natural-Sound-165 dataset downloader.

The 165 natural sounds stimulus set introduced in Norman-Haignere
et al. (2015) and reused in Kell et al. (2018), Tuckute et al. (2023),
and other auditory-cortex DNN studies. 165 clips of 2 seconds each,
organised by 11 hierarchical supercategories.

Source: http://mcdermottlab.mit.edu/svnh/Natural-Sound/Stimuli.html
"""

import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import soundfile as sf

from ..base import (
    BaseDatasetDownloader,
    DatasetInfo,
    DownloadConfig,
    SubsetConfig,
    coerce_subset_config,
    require_positive,
)
from ..bids import (
    create_bids_structure,
    create_dataset_description,
    create_events_files,
    write_dataset_description,
)
from ..utils import download_file_with_progress
from ..provenance import generated_by, subset_info

# The eleven categories every stimulus was assigned to by raters in
# Norman-Haignere et al. (2015), as the published assignment spells
# them.
NS165_SUPERCATEGORIES = (
    "Music",
    "Song",
    "EngSpeech",
    "ForSpeech",
    "HumVoc",
    "AniVoc",
    "HumNonVoc",
    "AniNonVoc",
    "Nature",
    "Mechanical",
    "EnvSound",
)

# The assignment itself, fetched from the authors' repository for
# the paper, which declares no licence.
NS165_CATEGORY_URL = (
    "https://raw.githubusercontent.com/snormanhaignere/"
    "natsound165-neuron2015/master/sounds/category_labels.csv"
)


def parse_category_labels(text: str) -> Dict[str, str]:
    """Read the published assignment of stimuli to categories.

    Parameters
    ----------
    text : str
        The contents of ``category_labels.csv``: one stimulus name and
        its category per line.

    Returns
    -------
    dict
        Stimulus name, without the ``.wav`` suffix, to category.
    """
    labels: Dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        name, _, category = line.partition(",")
        labels[name.strip()] = category.strip()
    return labels


def category_of(filename: str, labels: Dict[str, str]) -> str:
    """Return the category a stimulus was assigned to.

    Raises
    ------
    KeyError
        If the published assignment does not cover the stimulus. The
        category is not guessed from the filename.
    """
    stem = filename[:-4] if filename.endswith(".wav") else filename
    if stem not in labels:
        raise KeyError(f"{stem} is not in the published category assignment")
    return labels[stem]


def resolve_supercategories(names: Sequence[str]) -> set:
    """Check requested supercategories against the published eleven.

    Raises
    ------
    ValueError
        If a name is not one of the published categories.
    """
    unknown = sorted(set(names) - set(NS165_SUPERCATEGORIES))
    if unknown:
        raise ValueError(
            f"{unknown} are not Natural-Sounds-165 categories; the "
            f"published ones are {list(NS165_SUPERCATEGORIES)}"
        )
    return set(names)


NS165_ARCHIVE_URL = (
    "https://mcdermottlab.mit.edu/svnh/Natural-Sound/"
    "Stimuli_files/naturalsounds165.zip"
)
NS165_NUM_SAMPLES = 165
NS165_DURATION_S = 2.0
NS165_SAMPLE_RATE = 20000
NS165_HOMEPAGE = "http://mcdermottlab.mit.edu/svnh/Natural-Sound/Stimuli.html"

#: What the published assignment, ``category_labels.csv``, calls a
#: stimulus's category.
CATEGORY_ORIGINAL_NAME = "category"


#: Natural-Sounds-165 selects supercategories and the clips of each,
#: where a generic configuration counts categories and files.
_RENAMES = {
    "supercategories": "categories",
    "files_per_supercategory": "files_per_category",
}


def _refuse_generic_fields(subset_config: SubsetConfig) -> None:
    """Refuse a generic field Natural-Sounds-165 selects by another name.

    Raises
    ------
    ValueError
        If ``categories`` or ``files_per_category`` holds a value,
        naming the field Natural-Sounds-165 reads in its place.
    """
    for own, generic in _RENAMES.items():
        value = getattr(subset_config, generic, None)
        if value is not None:
            raise ValueError(
                f"{generic}={value!r} was given, and Natural-Sounds-165 "
                f"does not read {generic}. Pass {own}."
            )


@dataclass
class NaturalSounds165SubsetConfig(SubsetConfig):
    """Subset configuration for the Natural-Sound-165 stimulus set.

    Attributes
    ----------
    supercategories
        The published categories to keep; all eleven when unset.
    files_per_supercategory
        The clips taken from each kept category, in sorted filename
        order.
    random_seed
        Refused when given: the clips are taken in sorted filename
        order, and nothing is drawn at random.
    """

    supercategories: Optional[List[str]] = None
    files_per_supercategory: Optional[int] = None
    random_seed: Optional[int] = None

    def __post_init__(self) -> None:
        """Check the selection against what the source publishes.

        Raises
        ------
        ValueError
            If ``categories`` or ``files_per_category`` is given,
            naming ``supercategories`` or ``files_per_supercategory``,
            if ``supercategories`` is empty or names an unpublished
            category, ``files_per_supercategory`` is below one, or
            ``random_seed`` is given.
        """
        _refuse_generic_fields(self)
        super().__post_init__()
        if self.random_seed is not None:
            raise ValueError(
                f"random_seed={self.random_seed} was given, and "
                f"Natural-Sounds-165 draws nothing at random: the clips "
                f"of each category are taken in sorted filename order. "
                f"Leave random_seed unset."
            )
        require_positive(
            "files_per_supercategory", self.files_per_supercategory
        )
        if self.supercategories is not None:
            if not self.supercategories:
                raise ValueError(
                    "supercategories names no category; leave it unset "
                    "to keep all eleven."
                )
            resolve_supercategories(self.supercategories)

    def to_suffix(self, include_split: bool = True) -> str:
        """The directory-name fragment for this selection.

        Natural-Sounds-165 is selected by supercategory, so the
        elements are ``super-`` and ``fps-``; the other sets use
        ``cat-`` and ``fpc-``.
        """
        parts: List[str] = []
        if self.supercategories is not None:
            parts.append(f"super-{len(self.supercategories)}")
        if self.files_per_supercategory is not None:
            parts.append(f"fps-{self.files_per_supercategory}")
        return "_".join(parts)


class NaturalSounds165Downloader(BaseDatasetDownloader):
    """Downloader for the Natural-Sound-165 stimulus set."""

    #: The configuration class this dataset selects by.
    subset_config_class = NaturalSounds165SubsetConfig

    #: What the published assignment calls a stimulus's category.
    category_original_name = CATEGORY_ORIGINAL_NAME

    subset_config_renames = _RENAMES

    def __init__(
        self,
        config: Optional[DownloadConfig] = None,
        **kwargs: Any,
    ) -> None:
        """Set up the downloader; keywords beyond ``config`` are ignored."""
        super().__init__(config=config)

    @property
    def info(self) -> DatasetInfo:
        """The catalogue entry for ``natural-sounds-165``.

        Declares what the source is and how it may be read:
        its description, homepage, licence, citation, the
        retrieval modes it supports and the splits it
        publishes. Read by the registry and by the record
        written beside every constructed dataset.
        """
        return DatasetInfo(
            name="natural-sounds-165",
            description=(
                "165 natural sounds (2 s each) used in Norman-Haignere "
                "et al. (2015) and reused in Kell et al. (2018) and "
                "Tuckute et al. (2023) for auditory-cortex DNN "
                "comparisons."
            ),
            homepage=NS165_HOMEPAGE,
            license="Research use; see McDermott lab terms",
            license_id="custom",
            license_url=(
                "http://mcdermottlab.mit.edu/svnh/Natural-Sound/Stimuli.html"
            ),
            citation=(
                "Norman-Haignere, S., Kanwisher, N. G., & McDermott, "
                "J. H. (2015). Distinct cortical pathways for music "
                "and speech revealed by hypothesis-free voxel "
                "decomposition. Neuron, 88(6), 1281-1296. "
                "https://doi.org/10.1016/j.neuron.2015.11.035"
            ),
            size_gb=0.05,
            num_samples=NS165_NUM_SAMPLES,
            # The eleven categories listeners assigned the 165
            # sounds to, which is what a selection names.
            num_classes=len(NS165_SUPERCATEGORIES),
            modality="audio",
            source_urls=(NS165_ARCHIVE_URL,),
            source_ref_form="published-filename",
            retrieval_modes=("bulk",),
            tasks=["sound-event-recognition", "neuroscience-stimuli"],
            tags=["audio", "neuroscience", "natural-sounds"],
            has_predefined_splits=False,
            available_splits=[],
        )

    def _describe_and_record(
        self,
        dataset_dir,
    ):
        """Write the description and the events files."""
        desc = create_dataset_description(
            name=self.info.name,
            description=self.info.description,
            authors=[
                "Norman-Haignere, S.",
                "Kanwisher, N. G.",
                "McDermott, J. H.",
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

    def _write_selected_wavs(
        self,
        allowed_supers,
        dataset_dir,
        events,
        files_per_super,
        labels,
        stimuli_dir,
        subset_config,
        wav_paths,
    ):
        """Copy each selected clip into the stimuli tree.

        The lists passed in are appended to, which is how the
        caller reads what was written.
        """
        for wav in wav_paths:
            supercategory = category_of(wav.name, labels)
            if (
                allowed_supers is not None
                and supercategory not in allowed_supers
            ):
                continue
            cap = subset_config.files_per_supercategory
            if cap is not None and (
                files_per_super.get(supercategory, 0) >= cap
            ):
                continue
            files_per_super[supercategory] = (
                files_per_super.get(supercategory, 0) + 1
            )

            target_path = stimuli_dir / supercategory / wav.name
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(wav, target_path)

            sr, n_samples, channels = _probe_wav(target_path)
            duration_s = n_samples / float(sr) if sr else 0.0
            events.append(
                {
                    "stim_id": wav.stem,
                    "filename": wav.name,
                    "source_ref": wav.name,
                    "category": supercategory,
                    "duration_s": round(duration_s, 4),
                    "sample_rate": sr,
                    "channels": channels,
                    "stim_file": str(target_path.relative_to(dataset_dir)),
                }
            )

    def _write_selection(self, wav_paths, labels, dataset_dir, subset_config):
        """Check the selection can be met, then write its clips.

        Returns
        -------
        tuple of (list of dict, dict)
            The events rows and the clips written per supercategory.

        Raises
        ------
        ValueError
            If a selected supercategory holds fewer clips than
            ``files_per_supercategory``; nothing is written then.
        """
        allowed_supers = _allowed_supercategories(subset_config)
        _reject_short_supercategories(
            wav_paths,
            labels,
            allowed_supers,
            subset_config.files_per_supercategory,
        )
        structure = create_bids_structure(dataset_dir, create_stimuli_dir=True)
        events: List[Dict[str, Any]] = []
        files_per_super: Dict[str, int] = {}
        self._write_selected_wavs(
            allowed_supers,
            dataset_dir,
            events,
            files_per_super,
            labels,
            structure["stimuli"],
            subset_config,
            wav_paths,
        )
        return events, files_per_super

    def download(
        self,
        output_dir: Optional[str] = None,
        config: Optional[DownloadConfig] = None,
        archive_path: Optional[str] = None,
        category_labels_path: Optional[str] = None,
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

        subset_config = _ns165_subset_config(config.subset_config)
        dataset_dir = (
            Path(output_dir) if output_dir else Path(self.get_dataset_dir())
        )
        if not output_dir:
            if not self.check_existing_dataset(kwargs.get("force_download")):
                return {"dataset_dir": str(dataset_dir)}

        cache_dir = self.get_cache_dir()
        local_archive = (
            Path(archive_path)
            if archive_path
            else _ensure_archive(cache_dir, config)
        )

        # The archive is one flat directory, so the category of each
        # stimulus comes from the published assignment.
        labels = _ensure_category_labels(
            cache_dir, config, category_labels_path
        )
        events, files_per_super = self._write_selection(
            _unpack_wavs(local_archive, cache_dir),
            labels,
            dataset_dir,
            subset_config,
        )

        self._describe_and_record(dataset_dir)
        _write_ns165_events(dataset_dir, events)

        return {
            "dataset_dir": str(dataset_dir),
            "num_samples": len(events),
            "supercategories": sorted(files_per_super.keys()),
        }

    def verify(self, dataset_path: Union[str, Path]) -> bool:
        """Whether ``dataset_path`` holds a dataset this class wrote.

        Natural-Sounds-165 publishes no splits, so its single events
        file is named ``events_all.tsv`` and is required by name.
        """
        dataset_path = Path(dataset_path)
        if not (dataset_path / "dataset_description.json").is_file():
            return False
        return (dataset_path / "events_all.tsv").is_file()


def _ns165_subset_config(
    incoming: Optional[SubsetConfig],
) -> NaturalSounds165SubsetConfig:
    """Return a Natural-Sounds-165 configuration for whatever was passed.

    Every field Natural-Sounds-165 declares and the caller gave is
    carried over; a generic ``categories`` is read as
    ``supercategories`` and ``files_per_category`` as
    ``files_per_supercategory``.

    Parameters
    ----------
    incoming : SubsetConfig or None
        The configuration that was passed.

    Returns
    -------
    NaturalSounds165SubsetConfig
        ``incoming`` when it is one, otherwise a configuration built
        from the fields it holds; the defaults when it is None.

    Raises
    ------
    TypeError
        If ``incoming`` holds a value for a field Natural-Sounds-165
        does not read.
    ValueError
        If the configuration built is refused, as
        :class:`NaturalSounds165SubsetConfig` describes.
    """
    return coerce_subset_config(
        incoming, NaturalSounds165SubsetConfig, renames=_RENAMES
    )


def _allowed_supercategories(
    subset_config: NaturalSounds165SubsetConfig,
) -> Optional[set]:
    """Return the selected supercategories, or None to keep all.

    Parameters
    ----------
    subset_config : NaturalSounds165SubsetConfig
        Supplies the requested supercategory names.

    Returns
    -------
    set or None
        Resolved supercategory names, or None when none were named.
    """
    return (
        None
        if subset_config.supercategories is None
        else resolve_supercategories(subset_config.supercategories)
    )


def _reject_short_supercategories(
    wav_paths: Sequence[Path],
    labels: Dict[str, str],
    allowed: Optional[set],
    wanted: Optional[int],
) -> None:
    """Refuse a per-category count a selected category cannot fill.

    Raises
    ------
    ValueError
        If ``wanted`` is given and a selected supercategory holds
        fewer clips, naming the category and what it holds.
    """
    if wanted is None:
        return
    held: Dict[str, int] = {}
    for wav in wav_paths:
        category = category_of(wav.name, labels)
        held[category] = held.get(category, 0) + 1
    for category in sorted(held if allowed is None else allowed):
        if held.get(category, 0) < wanted:
            raise ValueError(
                f"files_per_supercategory asks for {wanted} clips of "
                f"{category!r}, which holds {held.get(category, 0)}."
            )


def _unpack_wavs(local_archive: Path, cache_dir: Path) -> List[Path]:
    """Extract the archive into a fresh directory and list its WAV files.

    Parameters
    ----------
    local_archive : Path
        The Natural-Sounds-165 zip archive.
    cache_dir : Path
        Cache directory; ``unpacked/`` under it is emptied first.

    Returns
    -------
    List[Path]
        The extracted WAV files, sorted.
    """
    unpack_dir = cache_dir / "unpacked"
    if unpack_dir.exists():
        shutil.rmtree(unpack_dir)
    unpack_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(local_archive) as zf:
        zf.extractall(unpack_dir)
    return sorted(unpack_dir.rglob("*.wav"))


def _write_ns165_events(
    dataset_dir: Path, events: List[Dict[str, Any]]
) -> None:
    """Sort the events rows and write them as the ``all`` split.

    Parameters
    ----------
    dataset_dir : Path
        Dataset root.
    events : List[Dict[str, Any]]
        Events rows, sorted in place by category and stimulus.
    """
    events.sort(key=lambda r: (r["category"], r["stim_id"]))
    create_events_files(
        dataset_dir=dataset_dir,
        split="all",
        events_data=events,
        metadata=_ns165_events_metadata(),
        category_original_name=CATEGORY_ORIGINAL_NAME,
    )


def _ensure_category_labels(
    cache_dir: Path,
    config: DownloadConfig,
    category_labels_path: Optional[str] = None,
) -> Dict[str, str]:
    """Return the published category assignment, caching the download.

    Parameters
    ----------
    cache_dir : Path
        Where the fetched assignment is kept.
    config : DownloadConfig
        Supplies the timeout and progress setting.
    category_labels_path : str, optional
        A local copy to read, so nothing is fetched; ``archive_path``
        does the same for the archive.

    Raises
    ------
    RuntimeError
        If the assignment cannot be obtained.
    """
    if category_labels_path:
        return parse_category_labels(Path(category_labels_path).read_text())

    target = Path(cache_dir) / "category_labels.csv"
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        download_file_with_progress(
            url=NS165_CATEGORY_URL,
            filepath=target,
            timeout=getattr(config, "timeout", 300),
            show_progress=getattr(config, "show_progress", True),
        )
    if not target.is_file():
        raise RuntimeError(
            f"the Natural-Sounds-165 category assignment could not be "
            f"fetched from {NS165_CATEGORY_URL}"
        )
    return parse_category_labels(target.read_text())


def _ensure_archive(cache_dir: Path, config: DownloadConfig) -> Path:
    """Return the cached archive, downloading it into ``cache_dir`` first
    when it is absent or empty.

    Raises
    ------
    FileNotFoundError
        If the archive cannot be downloaded.
    """
    archive_path = cache_dir / "naturalsounds165.zip"
    if archive_path.is_file() and archive_path.stat().st_size > 0:
        return archive_path
    ok = download_file_with_progress(
        url=NS165_ARCHIVE_URL,
        filepath=archive_path,
        timeout=getattr(config, "timeout", 300),
        chunk_size=getattr(config, "chunk_size", 8192),
        show_progress=getattr(config, "show_progress", True),
        max_retries=getattr(config, "max_retries", 3),
    )
    if not ok or not archive_path.is_file():
        raise FileNotFoundError(
            f"Failed to download Natural-Sound-165 archive from "
            f"{NS165_ARCHIVE_URL}. Provide the archive locally via "
            f"the 'archive_path' argument to .download() if the "
            f"source server is unreachable."
        )
    return archive_path


def _probe_wav(path: Path) -> tuple:
    """Return a WAV file's sample rate, frame count and channel count."""
    info = sf.info(str(path))
    return int(info.samplerate), int(info.frames), int(info.channels)


def _ns165_events_metadata() -> Dict[str, Dict[str, str]]:
    """Return the description of each Natural-Sounds-165 events column."""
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
            "Description": "Audio filename within the supercategory folder.",
            "LongName": "Audio Filename",
        },
        "category": {
            "Description": (
                "Category listeners assigned the sound to in "
                "Norman-Haignere et al. (2015), as the published "
                "assignment spells it: one of "
                f"{', '.join(NS165_SUPERCATEGORIES)}."
            ),
            "LongName": "Category",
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
