"""
Base classes for dataset downloaders.

This module provides abstract base classes and common data structures
for implementing dataset downloaders.
"""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from .naming import (
    category_entity,
    fraction_entity,
    request_parts,
    split_entity,
)
from typing import Any, Dict, List, Optional, Sequence, Union

import dataclasses
import functools

from dnndatasets.access import AccessRequirement
from dnndatasets.bids import count_stimuli, create_readme
from dnndatasets.checksums import write_manifest
from dnndatasets.citations.auto_save import (
    save_citation_boilerplate_on_download,
)
from dnndatasets.provenance import CODE_URL, package_version
from dnndatasets.exclusion import excluded_refs
from dnndatasets.sources import resolve_revision
from dnndatasets.version_control import place_under_version_control
from dnndatasets.vocabulary import LICENSE_IDS_REQUIRING_URL


@dataclass
class DatasetInfo:
    """Metadata and descriptive information about a dataset.

    This dataclass stores metadata about a dataset including
    its name, description, licensing, size, and structure. It's used by
    dataset downloaders to provide consistent information across all datasets.

    Attributes
    ----------
    name : str
        Unique identifier for the dataset (e.g., 'imagenet1k', 'food101').
    description : str
        Human-readable description of the dataset's content and purpose.
    homepage : str, optional
        URL to the dataset's official homepage or documentation.
    license : str, optional
        License under which the dataset is distributed (e.g., 'CC BY 4.0').
    citation : str, optional
        BibTeX citation or reference for the dataset.
    version : str, optional
        Version identifier of the dataset.
    size_gb : float, optional
        Approximate size of the full dataset in gigabytes.
    num_samples : int, optional
        Total number of samples/images in the full dataset.
    num_classes : int, optional
        Number of categories/classes in the dataset.
    modality : str, default='image'
        Type of data: 'image', 'audio', 'text', or 'multimodal'.
    tasks : List[str]
        List of tasks the dataset supports
        (e.g., ['classification', 'detection']).
    tags : List[str]
        Descriptive tags for categorization
        (e.g., ['vision', 'faces', 'synthetic']).
    has_predefined_splits : bool, default=False
        Whether the dataset has official train/val/test splits.
    available_splits : List[str]
        Names of available splits if has_predefined_splits is True.

    Examples
    --------
    >>> info = DatasetInfo(
    ...     name='imagenet1k',
    ...     description='Large-scale image classification dataset',
    ...     size_gb=144.0,
    ...     num_samples=1281167,
    ...     num_classes=1000,
    ...     has_predefined_splits=True,
    ...     available_splits=['train', 'validation']
    ... )
    """

    name: str
    description: str
    homepage: Optional[str] = None
    license: Optional[str] = None
    # Identifier the overview page filters on, from
    # dnndatasets.vocabulary.LICENSE_IDS. `license` keeps the prose
    # a human reads; this is what a filter can group by.
    license_id: Optional[str] = None
    # Where the terms are published. Required when license_id does
    # not explain itself, i.e. 'custom' or 'mixed'.
    license_url: Optional[str] = None
    citation: Optional[str] = None
    version: Optional[str] = None
    size_gb: Optional[float] = None
    num_samples: Optional[int] = None
    num_classes: Optional[int] = None
    modality: str = "image"  # image, audio, text, multimodal
    tasks: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    has_predefined_splits: bool = False  # True for ImageNet, CIFAR, etc.
    available_splits: List[str] = field(default_factory=list)  # train/val/test
    # Set when the dataset is released only under an agreement;
    # see dnndatasets.access for the two-step download it implies.
    access: Optional[AccessRequirement] = None
    # How the source can be read: "stream" for item-by-item
    # retrieval, "bulk" for fetching a split or archive whole.
    # Declared per dataset, in preferred order.
    retrieval_modes: tuple = ()
    # Where the data is actually fetched from, so that a source
    # going away can be told from a fault in the package.
    source_urls: tuple = ()
    # How an events row addresses an item within the source, which
    # differs by what the source publishes: a Hub-streamed split has
    # no filenames, so an item is a position qualified by its split;
    # an archive member has a path; a dataset published as files has
    # the publisher's filename. One meaning, several forms, and the
    # form is declared so a reader of an events file need not guess.
    source_ref_form: Optional[str] = None
    # The Hugging Face dataset repository, where the source is one.
    # A repository is a git repository, so the revision a download
    # read is recorded beside the items it took. Left unset for a
    # source fetched from its publisher over plain HTTP, which has no
    # revision to record.
    repo_id: Optional[str] = None

    @property
    def stated_license(self) -> Optional[str]:
        """The licence a set's description states.

        The SPDX identifier where the source has one, and the terms
        as ``license`` words them where its identifier is ``custom``
        or ``mixed`` or not given.
        """
        if (
            self.license_id
            and self.license_id not in LICENSE_IDS_REQUIRING_URL
        ):
            return self.license_id
        return self.license


def require_choice(name: str, value: Any, allowed: Sequence[Any]) -> None:
    """Raise if ``value`` is not one of the ``allowed`` values.

    Raises
    ------
    ValueError
        If ``value`` is not in ``allowed``.
    """
    if value not in allowed:
        raise ValueError(
            f"{name} must be one of {list(allowed)}; got {value!r}."
        )


def require_positive(name: str, value: Optional[int]) -> None:
    """Raise if a count or limit that was given is below one.

    ``None`` means the count was not given and passes.

    Raises
    ------
    ValueError
        If ``value`` is below one.
    """
    if value is not None and value < 1:
        raise ValueError(f"{name} must be at least 1; got {value}.")


def require_matching_count(
    num_categories: Optional[int], selected: Optional[int], field: str
) -> None:
    """Raise if ``num_categories`` disagrees with the categories given.

    Parameters
    ----------
    num_categories : int or None
        The count the caller gave, or None.
    selected : int or None
        How many categories ``field`` selects, or None when the
        categories are not given as a list.
    field : str
        The field holding the categories, named in the error.

    Raises
    ------
    ValueError
        If both counts are given and differ.
    """
    if num_categories is None or selected is None:
        return
    if num_categories != selected:
        raise ValueError(
            f"num_categories={num_categories} disagrees with the "
            f"{selected} categories {field} selects. Give the "
            f"categories alone, or a count that matches them."
        )


def semantic_category_count(
    groups: Sequence[str], table: Dict[str, Any], dataset: str
) -> int:
    """How many categories the named semantic groups hold together.

    A category held by several of the groups is counted once.

    Parameters
    ----------
    groups : sequence of str
        Names of groups in ``table``.
    table : dict
        Each group's entry, listing its members under ``categories``.
    dataset : str
        The dataset's name, used in the error.

    Raises
    ------
    ValueError
        If a group is not in ``table``.
    """
    unknown = [group for group in groups if group not in table]
    if unknown:
        raise ValueError(
            f"{unknown} are not {dataset} groups. The groups are "
            f"{sorted(table)}."
        )
    members = set()
    for group in groups:
        members.update(table[group]["categories"])
    return len(members)


def listed_categories(
    config: Any, table: Dict[str, Any], dataset: str
) -> tuple:
    """The field listing a configuration's categories, and its count.

    The fields are read in the order a download resolves them:
    ``category_ids``, ``category_names``, ``categories``, then
    ``semantic_categories``, whose groups are counted through
    ``table``.

    Returns
    -------
    tuple
        The field's name and the number of categories it selects, or
        ``(None, None)`` when no field lists them.

    Raises
    ------
    ValueError
        See :func:`semantic_category_count`.
    """
    for name in ("category_ids", "category_names", "categories"):
        value = getattr(config, name, None)
        if value is not None:
            return name, len(value)
    groups = getattr(config, "semantic_categories", None)
    if groups is not None:
        return "semantic_categories", semantic_category_count(
            groups, table, dataset
        )
    return None, None


def category_count(
    requested: Optional[int], default: int, available: int
) -> int:
    """The number of categories a request selects.

    ``requested`` is used when given and ``default`` otherwise.

    Raises
    ------
    ValueError
        If ``requested`` is below one or above ``available``.
    """
    if requested is None:
        return default
    if not 1 <= requested <= available:
        raise ValueError(
            f"num_categories must be between 1 and {available}; "
            f"got {requested}."
        )
    return requested


@dataclass
class SubsetConfig:
    """Configuration for creating dataset subsets.

    This class defines how to select a subset of a larger dataset. It supports
    various selection criteria including identity ranges, category selection,
    split specification, and sampling strategies.

    Attributes
    ----------
    start_id : int, optional
        Start of an identity range. The DigiFace downloaders, the only
        ones that read it, refuse it: it reached their choice of
        archive and never bounded what was extracted from one. Select
        with ``num_identities``.
    end_id : int, optional
        End of an identity range, refused with ``start_id``.
    num_identities : int, optional
        Number of identities/classes to select from the beginning.
    num_samples : int, optional
        Total number of samples to select.
    categories : List[str], optional
        Specific category names/IDs to include in the subset.
    class_indices : List[int], optional
        Specific class indices to include in the subset.
    files_per_category : int, optional
        Number of files/samples to select per category (for balanced subsets).
    split : str, optional
        Which split to use ('train', 'val', 'test', 'validation').
    splits : List[str], optional
        Multiple splits to include.
    sample_fraction : float, optional
        Fraction of data to sample (0.0 to 1.0).
    random_seed : int, optional
        Random seed for reproducible sampling. Important for creating
        consistent train/test splits across runs.

    Examples
    --------
    Select first 100 identities:

    >>> config = SubsetConfig(num_identities=100)

    Select 50 images per category from 200 categories:

    >>> config = SubsetConfig(
    ...     num_identities=200,
    ...     files_per_category=50,
    ...     random_seed=42
    ... )

    Select specific categories from validation split:

    >>> config = SubsetConfig(
    ...     categories=['n02084071', 'n02121808'],
    ...     split='validation',
    ...     files_per_category=100
    ... )
    """

    # Identity/sample range
    start_id: Optional[int] = None
    end_id: Optional[int] = None
    num_identities: Optional[int] = None
    num_samples: Optional[int] = None

    # Category/class selection
    categories: Optional[List[str]] = None
    class_indices: Optional[List[int]] = None
    files_per_category: Optional[int] = None  # Number of files per category

    # Split specification
    split: Optional[str] = None  # train, val, test, etc.
    splits: Optional[List[str]] = None  # Multiple splits
    sample_fraction: Optional[float] = None  # Sample a fraction of data

    # Individual items to leave out, named by the source_ref an
    # events row carries. exclude_items_from reads them out of a
    # previous stimulus set, which is how two sibling sets are made to
    # hold none of each other's items. Excluding a previous set's
    # *classes* is a different request, served by
    # exclude_existing_dataset.
    exclude_items: Optional[List[str]] = None
    exclude_items_from: Optional[Union[str, List[str]]] = None

    def __post_init__(self) -> None:
        """Check the file limit and normalise the split fields.

        Raises
        ------
        ValueError
            If ``files_per_category`` is below one, or both ``split``
            and ``splits`` are given.
        """
        require_positive("files_per_category", self.files_per_category)
        self._normalise_split()

    def _normalise_split(self) -> None:
        """Read a singular ``split`` as a one-element ``splits``.

        Datasets select by ``splits``. A configuration carrying only
        the singular field selects nothing, so it is normalised here,
        before any subclass validates the splits it was given.

        Raises
        ------
        ValueError
            If both fields are given, since nothing states which one
            the caller meant.
        """
        if self.split is None:
            return
        if self.splits:
            raise ValueError(
                f"both split={self.split!r} and splits={self.splits!r} "
                f"were given, and they state the same thing two ways. "
                f"Pass whichever one you mean."
            )
        self.splits = [self.split]

    # Reproducibility
    random_seed: Optional[int] = None  # Random seed for reproducible sampling

    def to_suffix(self, include_split: bool = True) -> str:
        """Generate suffix for dataset directory name."""
        parts = []

        # Name every split held, in the order requested
        if self.splits and include_split:
            parts.append(split_entity(self.splits))

        # Add subset range or count information
        if self.start_id is not None and self.end_id is not None:
            parts.append(f"subset-{self.start_id}to{self.end_id}")
        elif self.num_identities is not None:
            parts.append(f"subset-0to{self.num_identities}")
        elif self.num_samples is not None:
            parts.append(f"samples-{self.num_samples}")

        # Add category information (truncate if many categories)
        if self.categories:
            parts.append(category_entity(self.categories))

        # Add sampling fraction if specified
        if self.sample_fraction is not None:
            parts.append(fraction_entity(self.sample_fraction))

        return "_".join(parts) if parts else "full"


#: Subset fields every downloader reads, whichever class it declares:
#: ``resolve_retrieval_mode`` takes ``streaming`` as a request for a
#: retrieval mode.
DOWNLOADER_SUBSET_FIELDS = frozenset({"streaming"})


def _field_default(declared: dataclasses.Field) -> Any:
    """The value a dataclass field takes when nobody gives one."""
    if declared.default is not dataclasses.MISSING:
        return declared.default
    if declared.default_factory is not dataclasses.MISSING:
        return declared.default_factory()
    return dataclasses.MISSING


def caller_set_fields(incoming: Any) -> Dict[str, Any]:
    """The fields a subset configuration holds a value for.

    A declared field counts when it holds something other than
    ``None`` and other than its class's default; an attribute set on
    the instance counts when it holds something other than ``None``.
    Attributes whose names start with an underscore belong to the
    package and do not count.
    """
    defaults = {}
    if dataclasses.is_dataclass(incoming):
        defaults = {
            declared.name: _field_default(declared)
            for declared in dataclasses.fields(incoming)
        }
    return {
        name: value
        for name, value in vars(incoming).items()
        if value is not None
        and not name.startswith("_")
        and not (name in defaults and value == defaults[name])
    }


def reject_undeclared_fields(
    incoming: Any,
    target_cls: type,
    renames: Optional[Dict[str, str]] = None,
) -> None:
    """Refuse a subset field the dataset's configuration does not read.

    A field is read when ``target_cls`` declares it, when ``renames``
    maps one of its fields to it, or when it is one of
    :data:`DOWNLOADER_SUBSET_FIELDS`.

    Raises
    ------
    TypeError
        Naming every field ``incoming`` holds a value for that is not
        read.
    """
    read = {declared.name for declared in dataclasses.fields(target_cls)}
    read |= set((renames or {}).values()) | DOWNLOADER_SUBSET_FIELDS
    undeclared = sorted(set(caller_set_fields(incoming)) - read)
    if undeclared:
        raise TypeError(
            f"{target_cls.__name__} declares no field named "
            f"{', '.join(repr(name) for name in undeclared)}; "
            f"it declares {sorted(read)}."
        )


def _carried_fields(
    incoming: Any, target_cls: type, renames: Dict[str, str]
) -> Dict[str, Any]:
    """The values ``incoming`` holds for the fields ``target_cls`` reads.

    A field ``renames`` maps takes the value of its generic source
    when it holds none of its own. A generic source of a rename is not
    carried under its own name, so the target reads it under one name
    only.
    """
    generic_names = set(renames.values())
    given = {}
    for declared in dataclasses.fields(target_cls):
        if declared.name in generic_names:
            continue
        value = getattr(incoming, declared.name, None)
        if value is None and declared.name in renames:
            value = getattr(incoming, renames[declared.name], None)
        if value is not None:
            given[declared.name] = value
    return given


def coerce_subset_config(
    incoming: Optional[SubsetConfig],
    target_cls: type,
    renames: Optional[Dict[str, str]] = None,
) -> Any:
    """Rebuild a subset configuration as the one a dataset declares.

    A dataset reached through the generic :class:`SubsetConfig` (by
    the registry, or by a caller who did not import its own class)
    needs that configuration as its own type. Every field the target
    declares and the caller gave a value for is carried over, whether
    the generic class declares it or the caller set it on the
    instance; a field nobody asked for leaves the target's default
    standing: ecoset keeps its three published ``splits`` when a
    generic configuration leaves ``splits`` as ``None``. A
    singular ``split`` is passed on alone, and the target reads it as
    its one-element ``splits``.

    Parameters
    ----------
    incoming : SubsetConfig, optional
        What the caller passed. Returned unchanged when it is already
        of the target type.
    target_cls : type
        The dataclass the dataset reads its selection from.
    renames : dict, optional
        Maps a target field to the generic field it comes from, for a
        dataset that counts classes and clips where the generic
        configuration counts categories and files. A value given under
        the target field's own name is taken first. A generic field
        renamed this way is carried over under the target's name only.

    Returns
    -------
    An instance of ``target_cls``.

    Raises
    ------
    TypeError
        If ``incoming`` holds a value for a field the target does not
        read. See :func:`reject_undeclared_fields`.
    """
    if incoming is None:
        return target_cls()
    reject_undeclared_fields(incoming, target_cls, renames)
    if isinstance(incoming, target_cls):
        return incoming
    given = _carried_fields(incoming, target_cls, renames or {})
    split = getattr(incoming, "split", None)
    if split is not None and given.get("splits") == [split]:
        del given["splits"]
    return target_cls(**given)


@dataclass
class DownloadConfig:
    """Configuration for dataset download operations.

    This class controls all aspects of dataset downloading including storage
    locations, subset selection, network behavior, and file handling.

    Attributes
    ----------
    data_dir : str or Path, default='./dnndatasets'
        Directory where datasets will be stored.
    cache_dir : str or Path, optional
        Separate directory for temporary files and caches. If None, uses
        './dnndatasets/cache' in the current working directory.
    subset_config : SubsetConfig, optional
        Configuration for creating a dataset subset. If None, downloads
        the full dataset.
    splits : List[str], default=['train', 'test']
        Which dataset splits to download (for datasets with predefined splits).
    use_bids_naming : bool, default=True
        Whether to use BIDS-inspired naming conventions for dataset directories
        (e.g., 'ds-imagenet1k_split-train_cat-50').
    dataset_prefix : str, default='ds'
        Prefix for BIDS-style dataset directory names.
    force_download : bool, default=False
        If True, re-download even if dataset already exists.
    verify_integrity : bool, default=True
        Whether to verify file checksums after download.
    extract_archives : bool, default=True
        Whether to automatically extract downloaded archives. No
        built-in downloader reads this field; each extracts what its
        source requires whatever its value.
    cleanup_archives : bool, default=False
        Whether to delete archive files after extraction. No built-in
        downloader reads this field, so setting it deletes nothing.
    max_retries : int, default=3
        Number of times to retry failed downloads.
    timeout : int, default=300
        Timeout in seconds for network requests.
    chunk_size : int, default=8192
        Size of chunks for streaming downloads (in bytes).
    show_progress : bool, default=True
        Whether to display download progress bars.
    verbose : bool, default=True
        Whether to print detailed logging information.
    auth_token : str, optional
        Authentication token for datasets requiring authorization.
    username : str, optional
        Username for datasets requiring authentication.
    password : str, optional
        Password for datasets requiring authentication.

    Examples
    --------
    Basic configuration for downloading to custom directory:

    >>> config = DownloadConfig(data_dir="/data/datasets")

    Download subset with integrity verification disabled:

    >>> config = DownloadConfig(
    ...     data_dir="./data",
    ...     subset_config=SubsetConfig(num_identities=100),
    ...     verify_integrity=False
    ... )

    Production configuration with retry logic:

    >>> config = DownloadConfig(
    ...     data_dir="/mnt/datasets",
    ...     max_retries=5,
    ...     timeout=600,
    ...     verbose=True
    ... )
    """

    # Basic download settings
    data_dir: Union[str, Path] = "./dnndatasets"
    cache_dir: Optional[Union[str, Path]] = (
        None  # New: independent cache location
    )
    subset_config: Optional[SubsetConfig] = None
    splits: List[str] = field(default_factory=lambda: ["train", "test"])

    # BIDS-like naming
    use_bids_naming: bool = True
    dataset_prefix: str = "ds"

    # Download behavior
    force_download: bool = False
    verify_integrity: bool = True
    extract_archives: bool = True
    cleanup_archives: bool = False

    # Network settings
    max_retries: int = 3
    timeout: int = 300
    chunk_size: int = 8192

    # Progress and logging
    show_progress: bool = True
    verbose: bool = True
    # Place the finished stimulus set under DataLad version
    # control. Off by default: it creates a git-annex
    # repository and needs datalad installed.
    version_control: bool = False
    # Retrieval mode: "stream" or "bulk". Left unset, the
    # dataset's first declared mode is used.
    mode: Optional[str] = None
    # The commit of the source repository to read. Left unset, the
    # repository's current commit is resolved and recorded, so a set
    # can be rebuilt by passing back the revision it recorded.
    revision: Optional[str] = None

    # Authentication (for datasets requiring API keys/tokens)
    # repr=False: a repr reaches logs, tracebacks and debuggers.
    # auth_token and password are secrets; username identifies the
    # person who accepted the terms. All stay readable as
    # attributes.
    auth_token: Optional[str] = field(default=None, repr=False)
    username: Optional[str] = field(default=None, repr=False)
    password: Optional[str] = field(default=None, repr=False)

    @property
    def subset_size(self) -> Optional[int]:
        """Backward compatibility: get subset size from subset_config."""
        if self.subset_config:
            return self.subset_config.num_identities
        return None

    @subset_size.setter
    def subset_size(self, value: Optional[int]):
        """Backward compatibility: set subset size in subset_config."""
        if value is not None:
            if self.subset_config is None:
                self.subset_config = SubsetConfig(num_identities=value)
            else:
                self.subset_config.num_identities = value


class BaseDatasetInfo:
    """
    Base class for dataset metadata, naming, and BIDS utilities.

    This class provides common functionality for managing dataset
    metadata, directory naming (including the BIDS-inspired grammar),
    and
    dataset descriptions. It does NOT implement download logic -
    subclasses must implement their own download mechanisms.

    Parameters
    ----------
    config : DownloadConfig
        Configuration object controlling download behavior and paths.

    Attributes
    ----------
    config : DownloadConfig
        The configuration object passed during initialization.

    Notes
    -----
    Subclasses must implement the `info` property to return a DatasetInfo
    object describing the specific dataset.

    Examples
    --------
    Typically used as a base class for specific dataset implementations:

    >>> class MyDataset(BaseDatasetInfo):
    ...     @property
    ...     def info(self):
    ...         return DatasetInfo(
    ...             name='mydataset',
    ...             description='My custom dataset'
    ...         )
    """

    def __init__(self, config: DownloadConfig):
        """Initialize with download configuration.

        Parameters
        ----------
        config : DownloadConfig
            Configuration controlling download paths and behavior.
        """
        self.config = config

    @property
    def info(self) -> DatasetInfo:
        """Return dataset metadata. Subclasses must implement."""
        raise NotImplementedError("Subclasses must implement info property.")

    def get_dataset_dir(self) -> Path:
        """Get the directory where the dataset will be stored."""
        base_name = self.info.name
        # Build BIDS-style directory name if enabled
        if self.config.use_bids_naming:
            dir_name = f"{self.config.dataset_prefix}-{base_name}"
            # Append subset suffix if configured
            if self.config.subset_config:
                include_split = self.info.has_predefined_splits
                subset_suffix = self.config.subset_config.to_suffix(
                    include_split=include_split
                )
                if subset_suffix != "full":
                    dir_name = f"{dir_name}_{subset_suffix}"
            dir_name = self._with_request_parts(
                dir_name, self.config.subset_config
            )
        else:
            # Use simple dataset name
            dir_name = base_name
        return Path(self.config.data_dir) / dir_name

    def _with_request_parts(self, dir_name: str, subset_config) -> str:
        """``dir_name`` followed by the seed, where one is set, and the
        id of the request, so no two requests share a name."""
        parts = request_parts(
            self.info.name,
            subset_config,
            getattr(self.config, "revision", None),
        )
        return "_".join([dir_name, *parts])

    def is_downloaded(self) -> bool:
        """Check if dataset is already downloaded."""
        dataset_dir = self.get_dataset_dir()
        return dataset_dir.exists() and any(dataset_dir.iterdir())

    def get_cache_dir(self) -> Path:
        """Get the cache directory for this dataset.

        If cache_dir is specified in config, use
        <cache_dir>/<dataset_name>. Otherwise, use
        ./dnndatasets/cache/<dataset_name> in the current working
        directory.
        """
        # Use configured cache dir or default to local cache
        if getattr(self.config, "cache_dir", None):
            cache_dir = Path(self.config.cache_dir) / self.info.name
        else:
            cache_dir = Path.cwd() / "dnndatasets" / "cache" / self.info.name
        # Ensure cache directory exists
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir

    def write_dataset_description(self, dataset_dir: Path) -> Path:
        """Write BIDS dataset_description.json file."""
        desc_path = dataset_dir / "dataset_description.json"

        # Build base description dict following BIDS specification
        description = {
            "Name": self.info.name,
            "DatasetType": "raw",
            "Description": self.info.description,
            "GeneratedBy": [
                {
                    "Name": "dnndatasets",
                    "Version": package_version(),
                    "CodeURL": CODE_URL,
                }
            ],
            "DatasetCreated": datetime.now().isoformat(),
        }

        # Add optional fields if available in dataset info
        if self.info.stated_license:
            description["License"] = self.info.stated_license
        if self.info.homepage:
            description["HowToAcknowledge"] = f"See {self.info.homepage}"
        if self.info.citation:
            description["ReferencesAndLinks"] = [self.info.citation]
        if self.info.version:
            description["DatasetVersion"] = self.info.version

        # Write JSON file with pretty formatting
        with open(desc_path, "w") as f:
            json.dump(description, f, indent=2)

        return desc_path


def per_category_quota(
    available: int,
    files_per_category: Optional[int] = None,
    sample_fraction: Optional[float] = None,
) -> int:
    """How many of a category's ``available`` entries to keep.

    ``files_per_category`` is the number taken. ``sample_fraction`` is
    a share of the population, rounded to the nearest whole entry and
    to at least one.

    Raises
    ------
    ValueError
        If both are given, if the fraction is outside ``(0, 1]``, or if
        ``files_per_category`` is below one or exceeds ``available``.
    """
    require_positive("files_per_category", files_per_category)
    if files_per_category is not None and sample_fraction is not None:
        raise ValueError(
            "files_per_category and sample_fraction both set: a category "
            "takes a count or a share of what it holds, not both"
        )
    if sample_fraction is not None:
        if not 0 < sample_fraction <= 1:
            raise ValueError(
                f"sample_fraction must be within (0, 1], got "
                f"{sample_fraction}"
            )
        if available == 0:
            return 0
        return max(1, round(available * sample_fraction))
    if files_per_category is None:
        return available
    if files_per_category > available:
        raise ValueError(
            f"files_per_category={files_per_category} exceeds the "
            f"{available} items this category holds"
        )
    return files_per_category


def apply_streaming(
    config: "DownloadConfig", streaming: bool, subset_config_class: type
) -> None:
    """Record a downloader's ``streaming=True`` in its configuration.

    A configuration without a subset configuration receives a default
    one of ``subset_config_class``.

    Raises
    ------
    ValueError
        If the subset configuration states ``streaming=False``.
    """
    if not streaming:
        return
    if config.subset_config is None:
        config.subset_config = subset_config_class()
    if config.subset_config.streaming is False:
        raise ValueError(
            "streaming=True was passed to the downloader, but its subset "
            "configuration states streaming=False."
        )
    config.subset_config.streaming = True


def apply_config_options(
    config: "DownloadConfig", options: Dict[str, Any]
) -> None:
    """Set keyword options on a download configuration.

    Raises
    ------
    TypeError
        If an option is not a field of the configuration.
    """
    unknown = sorted(key for key in options if not hasattr(config, key))
    if unknown:
        raise TypeError(
            f"unknown configuration option(s): {', '.join(unknown)}."
        )
    for key, value in options.items():
        setattr(config, key, value)


class BaseDatasetDownloader(BaseDatasetInfo, ABC):
    """
    Abstract base class for dataset downloaders.

    This class provides a common interface and shared functionality
    for downloading various types of datasets.

    Each subclass implements ``download`` for its own source. Version
    control is applied here to whatever that returns: see
    ``__init_subclass__``.
    """

    def __init_subclass__(cls, **kwargs):
        """Complete the result a subclass's ``download`` returns.

        A subclass implements retrieval and nothing else. Counting the
        stimuli it wrote and placing the finished set under version
        control are wrapped around the subclass's own ``download``.

        The count is reported as ``num_stimuli``. Each downloader also
        keeps the name its own modality uses (``num_images``,
        ``num_clips``, ``num_samples``, ``num_identities``), so a
        caller that knows which dataset it asked for still finds it.

        The README and the citation material are written here too, so
        that a set a reader receives explains itself without the
        reader knowing which downloader produced it.

        ``checksums.tsv`` is written after those, so that it records
        them as well, and before version control, which commits what
        is there when it runs.
        """
        super().__init_subclass__(**kwargs)
        download = cls.__dict__.get("download")
        if download is None:
            return

        @functools.wraps(download)
        def download_and_version(self, *args, **kwargs):
            """Run the subclass's ``download``, then its shared duties.

            Wraps every subclass so that what is true of each constructed
            dataset happens here: the retrieval mode is resolved
            first, and afterwards the
            stimuli are counted, the README and citation material are
            written, the manifest of what the set holds is written over
            all of it, and the set is placed under version control when
            asked.
            """
            self.resolve_retrieval_mode()
            result = download(self, *args, **kwargs)
            if isinstance(result, dict) and result.get("dataset_dir"):
                result["num_stimuli"] = count_stimuli(result["dataset_dir"])
                create_readme(
                    result["dataset_dir"],
                    name=self.info.name,
                    description=self.info.description,
                )
                result["citation_files"] = (
                    save_citation_boilerplate_on_download(
                        self, result["dataset_dir"], result
                    )
                )
                write_manifest(result["dataset_dir"])
                self.apply_version_control(result["dataset_dir"])
            return result

        cls.download = download_and_version

    def resolve_retrieval_mode(self) -> str:
        """Return the retrieval mode to use, refusing an impossible one.

        A source declares what it supports: an archive cannot be
        streamed, and a streaming mirror has no bulk form. Where the
        source does both, the mode is passed on to the subset
        configuration as ``streaming``.

        Raises
        ------
        ValueError
            If the requested mode is not one the source supports.
        """
        modes = tuple(getattr(self.info, "retrieval_modes", ()) or ())
        if not modes:
            raise ValueError(f"{self.info.name} declares no retrieval modes.")

        subset_config = getattr(self.config, "subset_config", None)
        requested = getattr(self.config, "mode", None)

        if requested is None:
            # `streaming` predates `mode` and is still a documented way
            # to ask, so an explicit flag decides the mode either way.
            # Only an
            # unset flag falls through to what the source declares
            # first: read as a plain bool, a refusal was
            # indistinguishable from silence, and a source declaring
            # stream before bulk streamed for a caller who had asked
            # it not to.
            asked = getattr(subset_config, "streaming", None)
            if asked is None:
                requested = modes[0]
            else:
                requested = "stream" if asked else "bulk"

        if requested not in modes:
            raise ValueError(
                f"{self.info.name} supports {list(modes)} retrieval; "
                f"{requested!r} was requested."
            )

        if subset_config is not None and hasattr(subset_config, "streaming"):
            subset_config.streaming = requested == "stream"

        return requested

    def apply_version_control(self, dataset_dir: Any) -> None:
        """Place a finished stimulus set under version control.

        Does nothing unless ``version_control`` was asked for. The
        configuration is passed through so that the commit says how the
        set was built.
        """
        if not getattr(self.config, "version_control", False):
            return

        subset_config = getattr(self.config, "subset_config", None)
        configuration = None
        if subset_config is not None and dataclasses.is_dataclass(
            subset_config
        ):
            configuration = {
                key: value
                for key, value in dataclasses.asdict(subset_config).items()
                if value is not None
            }

        place_under_version_control(dataset_dir, configuration=configuration)

    #: Whether this dataset's selection reads ``sample_fraction``.
    #: A fraction needs the size of the population it is a fraction of,
    #: and most selections here count entries as they read them and
    #: never hold a category as a list. Subclasses that can honour it
    #: set this True; the rest refuse the request.
    honours_sample_fraction: bool = False

    #: Whether this dataset can leave out named items. Seven choose
    #: their items from a list settled before anything is read and so
    #: can; the rest choose inside the loop that extracts them, with
    #: nothing to filter, and refuse the request.
    honours_item_exclusion: bool = False

    #: Whether this dataset cuts the splits it is asked for out of one
    #: pool. Such a dataset publishes no splits, and its directory name
    #: carries the ``split-`` part all the same.
    cuts_own_splits: bool = False

    #: The configuration class this dataset selects by.
    subset_config_class: type = SubsetConfig

    #: Maps a field of ``subset_config_class`` to the generic field it
    #: is read from, for a dataset whose fields are named differently.
    subset_config_renames: Optional[Dict[str, str]] = None

    #: What the source dataset calls a stimulus's category. The events
    #: files of every dataset hold the category in a ``category``
    #: column, whose sidecar records this term as ``OriginalName``.
    #: Each dataset sets it.
    category_original_name: str

    def __init__(self, config: Optional[DownloadConfig] = None):
        """
        Initialize the downloader.

        Args:
            config: Download configuration. If None, uses default config.

        Raises:
            TypeError: If the subset configuration holds a value for a
                field this dataset's configuration class does not read.
            ValueError: If the configuration asks for a sample_fraction
                this dataset cannot honour.
        """
        self.config = config or DownloadConfig()
        self._info = None
        self._reject_undeclared_subset_fields()
        self._reject_unhonoured_fraction()
        self._reject_unhonoured_exclusion()

    def own_subset_config(self) -> Optional[SubsetConfig]:
        """The subset configuration as this dataset's own class.

        ``None`` when the configuration holds no subset configuration.
        The configuration itself is left as the caller passed it.

        Raises
        ------
        TypeError
            See :func:`coerce_subset_config`.
        """
        subset_config = getattr(self.config, "subset_config", None)
        if subset_config is None:
            return None
        return coerce_subset_config(
            subset_config,
            self.subset_config_class,
            renames=self.subset_config_renames,
        )

    def _naming_subset_config(self) -> Optional[SubsetConfig]:
        """The subset configuration the directory name is written from.

        This dataset's own subset configuration, as
        :meth:`own_subset_config` gives it. A dataset whose download
        settles part of the selection, such as the archives drawn
        from, gives a copy stating it, so the name given before a
        download is the name the download writes.
        """
        return self.own_subset_config()

    def _reject_undeclared_subset_fields(self) -> None:
        """Refuse a subset field this dataset's class does not read."""
        subset_config = getattr(self.config, "subset_config", None)
        if subset_config is None:
            return
        reject_undeclared_fields(
            subset_config,
            self.subset_config_class,
            renames=self.subset_config_renames,
        )

    #: The commit resolved for this download, cached so that every
    #: read of one download names the same one.
    _resolved_revision = None

    #: The items this download leaves out, read once per download.
    _excluded_refs = None

    @property
    def excluded_item_refs(self) -> frozenset:
        """The items this download leaves out, named by source_ref.

        Named directly, read out of a previous stimulus set, or both.
        """
        if self._excluded_refs is not None:
            return self._excluded_refs
        subset_config = getattr(self.config, "subset_config", None)
        refs = set(getattr(subset_config, "exclude_items", None) or ())
        previous = getattr(subset_config, "exclude_items_from", None)
        if previous:
            refs |= excluded_refs(previous, self.source_revision)
        self._excluded_refs = frozenset(refs)
        return self._excluded_refs

    @property
    def source_revision(self) -> Optional[str]:
        """The commit of the source repository this download reads.

        Resolved once and reused, with the configured ``auth_token``.
        ``None`` where the source is not a repository, in which case
        there is no revision to record.
        """
        repo_id = getattr(self.info, "repo_id", None)
        if not repo_id:
            return None
        if self._resolved_revision is None:
            self._resolved_revision = resolve_revision(
                repo_id,
                getattr(self.config, "revision", None),
                getattr(self.config, "auth_token", None),
            )
        return self._resolved_revision

    @property
    def source_splits(self) -> tuple:
        """The split names the source publishes, for the record.

        Empty unless ``has_predefined_splits`` is set: HMDB51 and
        UCF101 list ``available_splits=["all"]`` while publishing no
        splits, so the flag decides and the list only supplies the
        names.
        """
        if not getattr(self.info, "has_predefined_splits", False):
            return ()
        return tuple(getattr(self.info, "available_splits", ()) or ())

    def _reject_unhonoured_exclusion(self) -> None:
        """Refuse an item exclusion this dataset does not honour."""
        subset_config = getattr(self.config, "subset_config", None)
        asked = getattr(subset_config, "exclude_items", None) or getattr(
            subset_config, "exclude_items_from", None
        )
        if not asked or self.honours_item_exclusion:
            return
        raise ValueError(
            f"{self.info.name} cannot exclude individual items: it "
            f"chooses them while reading, so there is no list of "
            f"candidates to leave anything out of. Use "
            f"exclude_existing_dataset to leave out a previous set's "
            f"categories instead."
        )

    def _reject_unhonoured_fraction(self) -> None:
        """Refuse a ``sample_fraction`` this dataset does not honour."""
        subset_config = getattr(self.config, "subset_config", None)
        fraction = getattr(subset_config, "sample_fraction", None)
        if fraction is None or self.honours_sample_fraction:
            return
        raise ValueError(
            f"sample_fraction={fraction} was requested, but this dataset "
            f"selects its items while reading them and so cannot take a "
            f"share of a category whose size it does not yet know. Use "
            f"files_per_category instead."
        )

    @property
    @abstractmethod
    def info(self) -> DatasetInfo:
        """Get dataset information."""
        pass

    @abstractmethod
    def download(self, **kwargs) -> Dict[str, Any]:
        """
        Download the dataset.

        Returns:
            Dictionary containing download results, including paths to
            downloaded files and any metadata.
        """
        pass

    def verify(self, dataset_path: Union[str, Path]) -> bool:
        """Report whether a directory holds a complete stimulus set.

        A set is complete when it carries its description and at least
        one events file, ``events_<split>.tsv`` or the combined
        ``events.tsv``. Both are written last, so their presence means
        the retrieval finished.

        This is what a caller asks before trusting a directory it did
        not just write, so it is the same question for every dataset. A
        dataset needing more than this overrides it.

        Args:
            dataset_path: Path to the downloaded dataset.

        Returns:
            True if the directory holds a complete set.
        """
        root = Path(dataset_path)
        if not (root / "dataset_description.json").is_file():
            return False
        return any(root.rglob("events_*.tsv")) or any(root.rglob("events.tsv"))

    def get_dataset_dir(self) -> Path:
        """Get the directory where the dataset will be stored.

        The suffix is written by this dataset's own subset
        configuration class, coerced from whatever configuration the
        caller passed, so every field the caller set reaches the name
        as that class writes it.

        Where the source declares retrieval modes, the mode is resolved
        first, as ``download()`` resolves it, so the name given before
        a download is the name the download writes.

        The name ends with ``seed-<n>`` where the selection was given a
        seed, and always with ``id-`` and eight hex digits identifying
        the whole request (see :func:`dnndatasets.naming.request_parts`),
        so requests that differ in anything are written apart.

        Returns:
            Path to dataset directory with BIDS-like naming if enabled.

        Raises:
            TypeError: If the subset configuration holds a value for a
                field this dataset's configuration class does not read.
            ValueError: If the requested retrieval mode is not one the
                source supports.

        Examples:
            - Full dataset: ds-esc50_id-<8 hex>
            - Folds: ds-esc50_fold-13_id-<8 hex>
            - Seeded: ds-food101_split-train_cat-5_seed-42_id-<8 hex>
        """
        base_name = self.info.name
        if getattr(self.info, "retrieval_modes", ()):
            self.resolve_retrieval_mode()

        if self.config.use_bids_naming:
            # Start with BIDS prefix
            dir_name = f"{self.config.dataset_prefix}-{base_name}"

            # Add subset specification if provided
            subset_config = self._naming_subset_config()
            if subset_config is not None:
                # Name the splits of a dataset that publishes or cuts them
                include_split = (
                    self.info.has_predefined_splits or self.cuts_own_splits
                )
                subset_suffix = subset_config.to_suffix(
                    include_split=include_split
                )
                if subset_suffix not in ("", "full"):
                    dir_name = f"{dir_name}_{subset_suffix}"
            dir_name = self._with_request_parts(dir_name, subset_config)
        else:
            # Legacy naming: just the dataset name
            dir_name = base_name

        return Path(self.config.data_dir) / dir_name

    def is_complete(self) -> bool:
        """Whether the dataset directory holds a complete set.

        A directory that exists but fails :meth:`verify` holds the
        start of a download that did not finish.
        """
        dataset_dir = self.get_dataset_dir()
        return dataset_dir.is_dir() and self.verify(dataset_dir)

    def _existing_set(self, dataset_dir: Path) -> str:
        """Describe the set found at ``dataset_dir`` for a message."""
        if self.is_complete():
            return f"Dataset already exists at {dataset_dir}."
        return (
            f"{dataset_dir} holds an incomplete set, the start of a "
            f"download that did not finish."
        )

    def check_existing_dataset(self, force_download: bool = None) -> bool:
        """Check if dataset exists and handle user interaction.

        Args:
            force_download: If True, skip check and proceed. If False,
                raise error if exists. If None, prompt user.

        Returns:
            True if download should proceed, False if should skip.

        Raises:
            FileExistsError: If dataset exists and force_download=False;
                the message says whether the set on disk is complete.
        """
        # Dataset doesn't exist, proceed with download
        if not self.is_downloaded():
            return True

        dataset_dir = self.get_dataset_dir()

        # Use provided force_download parameter or fall back to config
        force = (
            force_download
            if force_download is not None
            else self.config.force_download
        )

        # Force download - proceed despite existing dataset
        if force:
            self.log(
                f"Dataset exists at {dataset_dir} but force_download=True; "
                f"proceeding with the download, which may overwrite "
                f"existing files.",
                level="WARNING",
            )
            return True
        # Explicitly prevent overwrite - raise error
        elif force is False:
            raise FileExistsError(
                f"{self._existing_set(dataset_dir)} "
                f"Use force_download=True to overwrite or choose a "
                f"different path."
            )
        # Interactive mode - prompt user for decision
        else:
            return self._prompt_before_overwrite(
                self._existing_set(dataset_dir)
            )

    @staticmethod
    def _prompt_before_overwrite(found: str) -> bool:
        """Ask whether to download over an existing dataset.

        Parameters
        ----------
        found : str
            What is on disk, naming the directory and whether the set
            there is complete.

        Returns
        -------
        bool
            True to proceed with the download, False to skip it.

        Raises
        ------
        KeyboardInterrupt
            If the user answers 'q' or 'quit'.
        """
        print(f"⚠️  {found}")
        while True:
            response = input("   Continue anyway? [y/N/q]: ").strip().lower()
            if response in ["y", "yes"]:
                print("   Proceeding with download...")
                return True
            elif response in ["n", "no", ""]:
                print("   Skipping download.")
                return False
            elif response in ["q", "quit"]:
                print("   Exiting.")
                raise KeyboardInterrupt("User cancelled download")
            else:
                print("   Please enter 'y' (yes), 'n' (no), or 'q' " "(quit)")

    def get_download_urls(self) -> List[str]:
        """Get list of URLs to download."""
        return []

    def create_dataset_description(
        self,
        authors: Optional[List[str]] = None,
        additional_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Create the dataset_description.json content.

        ``License`` is written when the dataset's metadata states one,
        and ``Authors`` when authors are given; each is left out
        otherwise.

        Args:
            authors: List of dataset authors/creators
            additional_info: Additional fields to include

        Returns:
            Dictionary with dataset description following BIDS spec
        """
        description = {
            "Name": self.info.name,
            "DatasetType": "raw",
            "Description": self.info.description,
            "GeneratedBy": [
                {
                    "Name": "DNNDatasets",
                    "Version": package_version(),
                    "Description": (
                        "Downloads datasets and builds stimulus sets "
                        "with recorded provenance"
                    ),
                    "CodeURL": CODE_URL,
                }
            ],
            "Created": datetime.now().isoformat(),
        }

        # Written only when stated: the source's licence by its
        # metadata, its authors by the caller.
        if self.info.stated_license:
            description["License"] = self.info.stated_license
        if authors:
            description["Authors"] = list(authors)

        self._add_reference_fields(description)

        # Add subset information if applicable
        if self.config.subset_config:
            description.update(self._subset_description_block())

        # Add any additional user-provided information
        if additional_info:
            description.update(additional_info)

        return description

    def _add_reference_fields(self, description: Dict[str, Any]) -> None:
        """Add the homepage, citation and version fields that are set.

        Parameters
        ----------
        description : dict
            Dataset description, updated in place.
        """
        if self.info.homepage:
            description["ReferencesAndLinks"] = [self.info.homepage]

        if self.info.citation:
            description["HowToAcknowledge"] = self.info.citation

        if self.info.version:
            description["DatasetVersion"] = self.info.version

    def _subset_description_block(self) -> Dict[str, Any]:
        """Return the ``SubsetInfo`` entry for the configured subset.

        Returns
        -------
        dict
            Mapping with one ``SubsetInfo`` key naming the subset's
            categories and split when they are set.
        """
        subset_info = {
            "SubsetInfo": {
                "IsSubset": True,
            }
        }

        sc = self.config.subset_config
        if sc.categories:
            subset_info["SubsetInfo"]["Categories"] = sc.categories

        if sc.split:
            subset_info["SubsetInfo"]["Split"] = sc.split

        return subset_info

    def write_dataset_description(
        self,
        dataset_dir: Optional[Path] = None,
        authors: Optional[List[str]] = None,
        additional_info: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Write BIDS dataset_description.json file.

        Args:
            dataset_dir: Directory to write to (defaults to get_dataset_dir())
            authors: List of authors
            additional_info: Additional fields

        Returns:
            Path to created dataset_description.json file
        """
        if dataset_dir is None:
            dataset_dir = self.get_dataset_dir()

        dataset_dir = Path(dataset_dir)
        dataset_dir.mkdir(parents=True, exist_ok=True)

        description = self.create_dataset_description(authors, additional_info)

        description_path = dataset_dir / "dataset_description.json"
        with open(description_path, "w") as f:
            json.dump(description, f, indent=2)

        self.log(f"Created dataset_description.json at {description_path}")
        return description_path

    def log(self, message: str, level: str = "INFO"):
        """Log a message if verbose mode is enabled."""
        if self.config.verbose:
            print(f"[{level}] {self.info.name}: {message}")

    def __str__(self) -> str:
        """Return the class name and the dataset name."""
        return f"{self.__class__.__name__}({self.info.name})"

    def __repr__(self) -> str:
        """Return the class name with the dataset's name and version."""
        return (
            f"{self.__class__.__name__}("
            f"name='{self.info.name}', "
            f"version='{self.info.version}')"
        )
