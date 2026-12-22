"""ecoset dataset downloader.

ecoset (Mehrer et al., 2021) is 1.5 million images over 565
basic-level categories, chosen to reflect the objects people name and
encounter.
Networks trained on it produce representations that predict human
neural and behavioural data better than ImageNet-trained ones, which is
what makes it interesting for comparing brains and deep networks.

The dataset is released under a licence that has to be read and
accepted before the archive's password is issued, so downloading it
takes two steps: accept the terms at the Code Ocean capsule below and
obtain the password, then pass that password in
:class:`~dnndatasets.base.DownloadConfig`. This package ships no
password and no other way in.

The archive is a single 154 GiB zip of stored, encrypted entries with
no per-category download. The downloader reads the central directory
once and then only the byte ranges of the entries it was asked for.

Source: https://codeocean.com/capsule/9570390
"""

import random
from dataclasses import dataclass, field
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

from ..access import AccessRequirement, resolve_credential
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
from ..remote_zip import RemoteZip, http_range_fetcher, remote_size
from ..naming import split_entity
from ..provenance import generated_by, subset_info

ECOSET_ARCHIVE_URL = "https://files.ikw.uni-osnabrueck.de/ml/ecoset/ecoset.zip"
ECOSET_LICENSE_URL = "https://codeocean.com/capsule/9570390"
ECOSET_HOMEPAGE = "https://www.kietzmannlab.org/ecoset/"
ECOSET_NUM_SAMPLES = 1500000
ECOSET_NUM_CATEGORIES = 565
ECOSET_SPLITS = ("train", "val", "test")

_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


@dataclass
class EcosetSubsetConfig(SubsetConfig):
    """Subset configuration for ecoset.

    Attributes
    ----------
    splits
        Which of the published splits to download. Default is all three.
    num_categories
        Optional cap on how many of the 565 categories to keep, drawn
        with ``random_seed``.
    files_per_category
        The number of images taken from each category in each split;
        a category holding fewer raises.
    categories
        Explicit category directory names, such as ``0001_man``. When
        given, ``num_categories`` is ignored.
    random_seed
        Seed for reproducible category and file sampling.
    """

    splits: List[str] = field(default_factory=lambda: list(ECOSET_SPLITS))
    num_categories: Optional[int] = None

    def __post_init__(self) -> None:
        """Check that every split is an ecoset split.

        A singular ``split`` given with the default ``splits`` is read
        as the one-element ``splits``.
        """
        default = list(ECOSET_SPLITS)
        if self.split is not None and list(self.splits or ()) == default:
            self.splits = None
        super().__post_init__()
        for split in self.splits:
            if split not in ECOSET_SPLITS:
                raise ValueError(
                    f"ecoset splits must be in {list(ECOSET_SPLITS)}; got "
                    f"{split!r}. Note the validation split is named 'val'."
                )

    def to_suffix(self, include_split: bool = True) -> str:
        """The directory-name fragment for this selection.

        Carries ``split-`` naming the splits in the order requested,
        only when they are not ecoset's full set, then ``cat-`` and
        ``fpc-`` when a count was asked for.
        """
        parts: List[str] = []
        if include_split and list(self.splits) != list(ECOSET_SPLITS):
            parts.append(split_entity(self.splits))
        if self.num_categories is not None:
            parts.append(f"cat-{self.num_categories}")
        if self.files_per_category is not None:
            parts.append(f"fpc-{self.files_per_category}")
        return "_".join(parts)


def parse_entry_name(name: str) -> Optional[Tuple[str, str, str]]:
    """Split an archive entry name into split, category and file.

    Returns None for directory entries and anything that is not an
    image, so the archive's own structure decides what counts.
    """
    parts = name.split("/")
    if len(parts) != 3 or not parts[2]:
        return None
    split, category, filename = parts
    if split not in ECOSET_SPLITS:
        return None
    if not filename.lower().endswith(_IMAGE_SUFFIXES):
        return None
    return split, category, filename


def categories_in(
    entries: Sequence[Any], splits: Optional[Sequence[str]] = None
) -> List[str]:
    """Return the category names present, in sorted order."""
    wanted = set(splits or ECOSET_SPLITS)
    found = set()
    for entry in entries:
        parsed = parse_entry_name(entry.name)
        if parsed and parsed[0] in wanted:
            found.add(parsed[1])
    return sorted(found)


def category_label_mapping(categories: Sequence[str]) -> Dict[str, int]:
    """Map category names to the labels 0 to N-1, in sorted order.

    N is the number of categories passed, so the labels number the
    selected categories only. Sorting by the directory name keeps
    ecoset's own order among them, but a label's value depends on the
    selection: the same category can carry different labels in
    subsets of different sizes. ``category`` and ``identity_folder``
    name a category the same way in every subset.
    """
    return {name: index for index, name in enumerate(sorted(categories))}


def select_categories(
    available: Sequence[str],
    categories: Optional[Sequence[str]] = None,
    num_categories: Optional[int] = None,
    random_seed: Optional[int] = None,
) -> List[str]:
    """Choose which categories to keep.

    An explicit list wins over a count, since naming categories is a
    more specific request than asking for some of them.

    Raises
    ------
    ValueError
        If ``categories`` is an empty list or names a category ecoset
        does not hold, or ``num_categories`` is below one or above the
        categories available.
    """
    if categories is not None:
        return _named_categories(available, categories)
    if num_categories is None:
        return sorted(available)

    pool = sorted(available)
    count = category_count(num_categories, len(pool), len(pool))
    if random_seed is None:
        return pool[:count]
    return sorted(random.Random(random_seed).sample(pool, count))


def _named_categories(
    available: Sequence[str], categories: Sequence[str]
) -> List[str]:
    """Return the named categories, sorted.

    Raises
    ------
    ValueError
        If the list is empty or names a category ecoset does not hold.
    """
    if not categories:
        raise ValueError(
            "categories is an empty list; name at least one ecoset "
            "category, or leave categories unset to keep all of them."
        )
    unknown = sorted(set(categories) - set(available))
    if unknown:
        raise ValueError(
            f"ecoset has no categories named {unknown}. Category "
            f"directories look like '0001_man'."
        )
    return sorted(categories)


def select_entries(
    entries: Sequence[Any],
    splits: Optional[Sequence[str]] = None,
    categories: Optional[Sequence[str]] = None,
    files_per_category: Optional[int] = None,
    sample_fraction: Optional[float] = None,
    random_seed: Optional[int] = None,
    exclude: Iterable[str] = (),
) -> List[Any]:
    """Return the entries to fetch, quota'd per category and split.

    ``exclude`` names entries to leave out, by the archive path an
    events row records as its ``source_ref``. They are dropped before
    the quota is applied, so a category short of its quota by an
    excluded entry fills it from the ones that remain.
    """
    wanted_splits = set(splits or ECOSET_SPLITS)
    wanted_categories = set(categories) if categories else None
    excluded = set(exclude)

    grouped: Dict[Tuple[str, str], List[Any]] = {}
    for entry in entries:
        if entry.name in excluded:
            continue
        parsed = parse_entry_name(entry.name)
        if not parsed:
            continue
        split, category, _ = parsed
        if split not in wanted_splits:
            continue
        if wanted_categories is not None and category not in wanted_categories:
            continue
        grouped.setdefault((split, category), []).append(entry)

    chosen: List[Any] = []
    for key in sorted(grouped):
        group = sorted(grouped[key], key=lambda item: item.name)
        chosen.extend(
            _cap(group, files_per_category, sample_fraction, random_seed)
        )
    return chosen


def _cap(
    group: List[Any],
    files_per_category: Optional[int],
    sample_fraction: Optional[float] = None,
    random_seed: Optional[int] = None,
) -> List[Any]:
    """Keep a count or a share of a category's entries.

    ecoset holds each category as a list before choosing, so a share of
    the population can be taken here; most selections in the package
    count entries as they read them and cannot.
    """
    keep = per_category_quota(len(group), files_per_category, sample_fraction)
    if keep >= len(group):
        return group
    if random_seed is None:
        return group[:keep]
    picked = random.Random(random_seed).sample(group, keep)
    return sorted(picked, key=lambda item: item.name)


def _coerce_subset_config(
    incoming: Optional[SubsetConfig],
) -> EcosetSubsetConfig:
    """Return an ecoset configuration for whatever was passed."""
    return coerce_subset_config(incoming, EcosetSubsetConfig)


def ecoset_events_metadata() -> Dict[str, Dict[str, str]]:
    """Describe the events columns for the JSON sidecar."""
    return {
        "source_ref": {
            "Description": (
                "Where this item is in the source, in the form this "
                "dataset's source_ref_form names"
            ),
            "LongName": "Source Reference",
        },
        "identity_folder": {
            "Description": "Category directory, such as '0001_man'.",
            "LongName": "Category Directory",
        },
        "label": {
            "Description": (
                "Integer label from 0 to N-1 over the N selected "
                "categories, assigned in ecoset's own category order."
            ),
            "LongName": "Class Label",
        },
        "category": {
            "Description": "Category name without its numeric prefix.",
            "LongName": "Category",
        },
        "split": {
            "Description": "Published split: train, val or test.",
            "LongName": "Split",
        },
        "image": {
            "Description": "Image filename.",
            "LongName": "Image",
        },
        "database": {
            "Description": "Source dataset name.",
            "LongName": "Database",
        },
        "stim_file": {
            "Description": "Path to the image, relative to the dataset.",
            "LongName": "Stimulus File",
        },
    }


def _class_name(category: str) -> str:
    """Strip ecoset's numeric prefix, leaving the readable name."""
    _, _, name = category.partition("_")
    return name or category


def _write_entries(
    archive: RemoteZip,
    wanted: Sequence[Any],
    password: bytes,
    stimuli_dir: Path,
    labels: Dict[str, int],
) -> Dict[str, List[Dict[str, Any]]]:
    """Decrypt and write the selected entries, returning rows per split.

    Parameters
    ----------
    archive : RemoteZip
        The Ecoset archive.
    wanted : sequence of entries
        The selected archive entries, in the order written.
    password : bytes
        The archive password.
    stimuli_dir : Path
        Directory the images are written under, by split and category.
    labels : Dict[str, int]
        Integer label of each selected category.

    Returns
    -------
    Dict[str, List[Dict[str, Any]]]
        Events rows of each split, in the order written.
    """
    rows: Dict[str, List[Dict[str, Any]]] = {}
    for entry in wanted:
        split, category, filename = parse_entry_name(entry.name)
        target = stimuli_dir / split / category
        target.mkdir(parents=True, exist_ok=True)
        (target / filename).write_bytes(archive.read(entry, pwd=password))
        rows.setdefault(split, []).append(
            {
                "source_ref": entry.name,
                "identity_folder": category,
                "label": labels[category],
                "category": _class_name(category),
                "split": split,
                "image": filename,
                "database": "ecoset",
                "stim_file": f"stimuli/{split}/{category}/{filename}",
            }
        )
    return rows


class EcosetDownloader(BaseDatasetDownloader):
    """Downloads ecoset images from its password-protected archive."""

    #: The configuration class this dataset selects by.
    subset_config_class = EcosetSubsetConfig

    #: What ecoset calls a stimulus's category.
    category_original_name = "category"

    #: ecoset holds each category as a list before choosing, so a share
    #: of the population can be taken.
    honours_sample_fraction = True
    honours_item_exclusion = True

    def __init__(self, config: Optional[DownloadConfig] = None) -> None:
        """Set up the downloader with ``config``."""
        super().__init__(config)

    @property
    def info(self) -> DatasetInfo:
        """The catalogue entry for ``ecoset``.

        Declares what the source is and how it may be read:
        its description, homepage, licence, citation, the
        retrieval modes it supports and the splits it
        publishes. Read by the registry and by the record
        written beside every constructed dataset.
        """
        return DatasetInfo(
            name="ecoset",
            description=(
                "1.5 million images over 565 basic-level categories "
                "reflecting the objects people name and encounter, used "
                "to train networks whose representations are compared "
                "with human neural and behavioural data."
            ),
            homepage=ECOSET_HOMEPAGE,
            license="CC BY-NC-SA 2.0",
            license_id="CC-BY-NC-SA-2.0",
            citation=(
                "Mehrer, J., Spoerer, C. J., Jones, E. C., Kriegeskorte, "
                "N., & Kietzmann, T. C. (2021). An ecologically motivated "
                "image dataset for deep learning yields better models of "
                "human vision. PNAS, 118(8), e2011417118."
            ),
            size_gb=154.2,
            num_samples=ECOSET_NUM_SAMPLES,
            num_classes=ECOSET_NUM_CATEGORIES,
            modality="image",
            source_urls=(ECOSET_ARCHIVE_URL,),
            source_ref_form="archive-path",
            retrieval_modes=("bulk",),
            tasks=["image-classification"],
            tags=["vision", "ecological", "basic-level-categories"],
            has_predefined_splits=True,
            available_splits=list(ECOSET_SPLITS),
            access=AccessRequirement(
                credential="password",
                obtain_url=ECOSET_LICENSE_URL,
                instructions=(
                    "Read the README and licence on the Code Ocean "
                    "capsule; it gives the archive password."
                ),
            ),
        )

    def _describe_and_record(
        self,
        dataset_dir,
        rows,
    ):
        """Write the description and the events files."""
        for split, events in rows.items():
            create_events_files(
                dataset_dir,
                split=split,
                events_data=sorted(
                    events,
                    key=lambda row: (row["identity_folder"], row["image"]),
                ),
                metadata=ecoset_events_metadata(),
                category_original_name=self.category_original_name,
            )

        write_dataset_description(
            dataset_dir,
            create_dataset_description(
                name=self.info.name,
                description=self.info.description,
                authors=[
                    "Johannes Mehrer",
                    "Courtney J. Spoerer",
                    "Emer C. Jones",
                    "Nikolaus Kriegeskorte",
                    "Tim C. Kietzmann",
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
            ),
        )

    def download(self, **kwargs: Any) -> Dict[str, Any]:
        """Fetch the requested subset, decrypting entry by entry.

        The credential is resolved first, so a download without one
        refuses before the archive is contacted.
        """
        config = self.config or DownloadConfig()
        password = resolve_credential(self.info, config).encode("utf-8")

        subset = _coerce_subset_config(config.subset_config)

        archive = RemoteZip(
            http_range_fetcher(
                ECOSET_ARCHIVE_URL,
                timeout=getattr(config, "timeout", 300),
            ),
            remote_size(
                ECOSET_ARCHIVE_URL,
                timeout=getattr(config, "timeout", 300),
            ),
        )
        entries = archive.entries()

        categories = select_categories(
            categories_in(entries, subset.splits),
            categories=subset.categories,
            num_categories=subset.num_categories,
            random_seed=subset.random_seed,
        )
        wanted = select_entries(
            entries,
            splits=subset.splits,
            categories=categories,
            files_per_category=subset.files_per_category,
            sample_fraction=subset.sample_fraction,
            random_seed=subset.random_seed,
            exclude=self.excluded_item_refs,
        )

        dataset_dir = self.get_dataset_dir()
        paths = create_bids_structure(dataset_dir)
        labels = category_label_mapping(categories)

        rows = _write_entries(
            archive, wanted, password, paths["stimuli"], labels
        )

        self._describe_and_record(
            dataset_dir,
            rows,
        )

        result: Dict[str, Any] = {
            "dataset_dir": str(dataset_dir),
            "num_samples": len(wanted),
            "samples_per_split": {k: len(v) for k, v in rows.items()},
            "categories": categories,
            "label_mapping": labels,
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
