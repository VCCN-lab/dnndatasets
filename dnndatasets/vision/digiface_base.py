"""Base classes for DigiFace dataset downloaders."""

import shutil
from pathlib import Path
from typing import Any, Callable, List, Optional, Union, Dict
from abc import abstractmethod
from ..partition import partition_items, reject_missing_ratios
from ..base import (
    BaseDatasetDownloader,
    DownloadConfig,
    DatasetInfo,
    SubsetConfig,
    apply_config_options,
    require_choice,
)
from dataclasses import dataclass

#: The authors of the DigiFace-1M paper, in its order.
DIGIFACE_AUTHORS = (
    "Bae, G.",
    "de La Gorce, M.",
    "Baltrušaitis, T.",
    "Hewitt, C.",
    "Chen, D.",
    "Valentin, J.",
    "Cipolla, R.",
    "Shen, J.",
)


def subset_number(spec: Union[str, int]) -> int:
    """Return the subset a specification names.

    Accepts a number, a numeric string, or a name such as
    ``"subset_3"``.

    Raises
    ------
    ValueError
        If the specification does not name a subset.
    """
    if isinstance(spec, int):
        return spec

    text = str(spec)
    number = text.split("_")[1] if "_" in text else text
    if not number.isdigit():
        raise ValueError(
            f"{spec!r} does not name a DigiFace subset; give a "
            "number, or a name such as 'subset_3'."
        )
    return int(number)


def subset_numbers(specs: List[Union[str, int]]) -> List[int]:
    """Return the subsets a list of specifications names, in order.

    Each is read by :func:`subset_number`, so one that cannot be read
    stops the request.
    """
    return sorted({subset_number(spec) for spec in specs})


def reject_counts_below_one(subset_config: Any) -> None:
    """Refuse an identity or image count that selects nothing.

    A count left unset keeps its documented default.

    Raises
    ------
    ValueError
        If ``num_identities`` or ``files_per_category`` is given and
        below one.
    """
    for name in ("num_identities", "files_per_category"):
        value = getattr(subset_config, name, None)
        if value is not None and value < 1:
            raise ValueError(
                f"{name} must be at least 1 when given; got {value}. "
                f"Leave it unset for the documented default."
            )


def as_subset_list(subsets: Any) -> list:
    """Return a subset specification as a list of specifications.

    A single number or string names one subset.
    """
    if isinstance(subsets, (int, str)):
        return [subsets]
    return list(subsets)


def config_with_selection(
    config: Optional[DownloadConfig],
    subset_config_class: Any,
    attribute: str,
    subset_spec: Any,
    subsets: Any,
) -> DownloadConfig:
    """Return a download configuration carrying a terse selection.

    ``subset_spec`` is read by ``from_simple_spec``: an integer is a
    count of identities and a list names subsets. ``subsets``, the
    value of the subsets keyword, always names subsets. A count and
    named subsets combine. The configuration passed in is left
    unchanged.

    Raises
    ------
    ValueError
        If either is given with a configuration that already carries a
        subset configuration, or both name subsets.
    """
    config = config if config is not None else DownloadConfig()
    if subset_spec is None and subsets is None:
        return config
    _reject_second_selection(config, attribute, subset_spec, subsets)
    subset_config = (
        subset_config_class.from_simple_spec(subset_spec)
        if subset_spec is not None
        else subset_config_class()
    )
    if subsets is not None:
        if getattr(subset_config, attribute) is not None:
            raise ValueError(
                f"subset_spec={subset_spec!r} and {attribute}="
                f"{subsets!r} both name subsets; name them once."
            )
        setattr(subset_config, attribute, as_subset_list(subsets))
    return DownloadConfig(
        **{**config.__dict__, "subset_config": subset_config}
    )


def _reject_second_selection(
    config: DownloadConfig, attribute: str, subset_spec: Any, subsets: Any
) -> None:
    """Refuse a terse selection beside a subset configuration.

    Raises
    ------
    ValueError
        If ``config`` already carries a subset configuration.
    """
    if config.subset_config is None:
        return
    given = [
        name
        for name, value in (("subset_spec", subset_spec), (attribute, subsets))
        if value is not None
    ]
    raise ValueError(
        f"{' and '.join(given)} given with a DownloadConfig that already "
        f"carries a subset_config; give the selection in one of them."
    )


def archive_cache_dir(config: DownloadConfig) -> Path:
    """Create and return the directory the archives are cached in.

    Parameters
    ----------
    config : DownloadConfig
        Supplies ``cache_dir``, or ``data_dir`` whose ``_cache``
        subdirectory is used when no cache directory is set.

    Returns
    -------
    Path
        The cache directory.
    """
    cache_dir = Path(config.cache_dir or (Path(config.data_dir) / "_cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def extract_member(zf: Any, member: str, out_path: Path) -> bool:
    """Copy one archive member to ``out_path`` unless a file is there.

    Parameters
    ----------
    zf : zipfile.ZipFile
        The open archive.
    member : str
        Name of the member to copy.
    out_path : Path
        Destination; its parent directory is created.

    Returns
    -------
    bool
        True when the member was copied, False when ``out_path``
        already existed.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        return False
    with zf.open(member) as src:
        with open(out_path, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return True


#: Seed of every random draw a DigiFace request leaves unseeded, so a
#: request draws the same archives, identities and splits each time.
DEFAULT_SEED = 42


@dataclass
class BaseDigiFaceSubsetConfig(SubsetConfig):
    """Base subset configuration for DigiFace datasets.

    ``random_seed`` seeds the draw of archives, identities and splits;
    it defaults to :data:`DEFAULT_SEED`. ``split_ratios`` names each
    requested split's share of an identity's images, and is needed
    when more than one split is requested.
    """

    random_seed: Optional[int] = DEFAULT_SEED
    split_ratios: Optional[Dict[str, float]] = None

    def __post_init__(self) -> None:
        """Refuse an identity or image count below one.

        Raises
        ------
        ValueError
            If ``num_identities`` or ``files_per_category`` is given
            and below one.
        """
        super().__post_init__()
        reject_counts_below_one(self)

    @abstractmethod
    def to_suffix(self, include_split: bool = True) -> str:
        """Generate BIDS-like suffix for the dataset."""
        pass


class BaseDigiFaceDownloader(BaseDatasetDownloader):
    """
    Base downloader for DigiFace datasets.
    Provides common functionality for DigiFace1M5 and DigiFace1M72.
    """

    # The splits are cut from each identity's images.
    cuts_own_splits = True

    @property
    def info(self) -> DatasetInfo:
        """The catalogue entry for ``this dataset``.

        Declares what the source is and how it may be read:
        its description, homepage, licence, citation, the
        retrieval modes it supports and the splits it
        publishes. Read by the registry and by the record
        written beside every constructed dataset.
        """
        return self._info

    @abstractmethod
    def get_subset_urls(self) -> Dict[int, str]:
        """Return mapping of subset numbers to download URLs."""
        pass

    @abstractmethod
    def get_subset_ranges(self) -> Dict[int, tuple]:
        """Return mapping of subset numbers to identity ranges."""
        pass

    def _initialize_common(
        self,
        config: Optional[DownloadConfig],
        subset_spec,
        subset_config_class,
        digiface_subsets,
        selection_mode: str,
        dataset_info: DatasetInfo,
        **kwargs,
    ):
        """Set up the selection the arguments give, and the metadata.

        ``subset_spec`` and the subsets keyword are read by
        :func:`config_with_selection`.
        """
        config = config_with_selection(
            config,
            subset_config_class,
            self._get_subset_attribute_name(),
            subset_spec,
            digiface_subsets,
        )

        require_choice(
            "selection_mode", selection_mode, ("sequential", "random")
        )
        self.selection_mode = selection_mode

        apply_config_options(config, kwargs)

        super().__init__(config=config)
        self._info = dataset_info

    def get_download_urls(self) -> List[str]:
        """Determine which subset URLs to download based on configuration.

        Raises
        ------
        ValueError
            If an identity range is named. See
            :meth:`_reject_identity_range`.
        """
        subset_urls = self.get_subset_urls()
        subset_config = self.config.subset_config
        urls_to_download = []

        # No configuration means download the first subset
        if not subset_config:
            return [subset_urls[1]]

        self._reject_identity_range(subset_config)
        reject_counts_below_one(subset_config)

        # Priority 1: Explicit subset selection (e.g., subset_3, subset_5)
        subset_attr = self._get_subset_attribute_name()
        if (
            hasattr(subset_config, subset_attr)
            and getattr(subset_config, subset_attr) is not None
        ):
            subsets = as_subset_list(getattr(subset_config, subset_attr))

            # Convert each subset specification to URL
            for subset_spec in subsets:
                subset_num = self._parse_subset_spec(subset_spec)
                if subset_num not in subset_urls:
                    raise ValueError(
                        f"subset {subset_num} does not exist; the "
                        f"published subsets are {sorted(subset_urls)}"
                    )
                urls_to_download.append(subset_urls[subset_num])

        # Priority 2: Specify desired number of identities
        elif subset_config.num_identities:
            urls_to_download = self._get_urls_for_num_identities(
                subset_config.num_identities, subset_urls
            )

        # Priority 3: Specify exact ID range (e.g., start_id=100, end_id=200)
        elif (
            subset_config.start_id is not None
            and subset_config.end_id is not None
        ):
            urls_to_download = self._get_urls_for_id_range(
                subset_config.start_id, subset_config.end_id, subset_urls
            )
        else:
            # Fallback: download minimal first subset
            urls_to_download.append(subset_urls[1])

        return urls_to_download

    def _fetch_archives(
        self, urls: List[str], cache_dir: Path, download: Callable
    ) -> List[Path]:
        """Download each archive not yet cached, and list them all.

        Parameters
        ----------
        urls : list of str
            Archive URLs, in the order they are returned.
        cache_dir : Path
            Directory the archives are kept in.
        download : callable
            Called as ``download(url, path, max_retries=...,
            timeout=..., show_progress=...)`` with the download
            configuration's values; returns whether the file was
            written.

        Returns
        -------
        list of Path
            The cached archive of each URL.

        Raises
        ------
        RuntimeError
            If an archive could not be downloaded.
        """
        zip_paths = []
        for url in urls:
            zip_name = url.split("/")[-1]
            zip_path = cache_dir / zip_name
            if not zip_path.exists():
                self.log(f"Downloading {zip_name}...")
                if not download(
                    url,
                    zip_path,
                    max_retries=self.config.max_retries,
                    timeout=self.config.timeout,
                    show_progress=self.config.show_progress,
                ):
                    raise RuntimeError(
                        f"{zip_name} could not be downloaded from {url}"
                    )
            else:
                self.log(f"Using cached {zip_name}")
            zip_paths.append(zip_path)
        return zip_paths

    @staticmethod
    def _assign_splits(events_data, subset_config):
        """Cut the extracted images into the requested splits.

        These sources publish no splits, so a request that names any
        is asking for the pool to be cut. Each identity's images are
        cut into the splits separately. The
        ``split`` each row carries is set here, and stays ``"n/a"``
        where nothing was asked for.

        Returns
        -------
        list of str
            The splits that were cut, for the record. Empty where the
            request named none, so nothing claims a cut.
        """
        requested = getattr(subset_config, "splits", None) or []
        if isinstance(requested, str):
            requested = [requested]
        if not requested or not events_data:
            return []

        by_identity = {}
        for row in events_data:
            by_identity.setdefault(row["identifier"], []).append(row)

        for identity, rows in by_identity.items():
            assigned = partition_items(
                rows,
                requested,
                getattr(subset_config, "split_ratios", None),
                seed=getattr(subset_config, "random_seed", None),
                stratum=str(identity),
            )
            for split, split_rows in assigned.items():
                for row in split_rows:
                    row["split"] = split
        return list(requested)

    @staticmethod
    def _reject_splits_without_ratios(subset_config: Any) -> None:
        """Refuse several splits with nothing saying how to cut them.

        Read before any archive is chosen, so a request the cut would
        refuse fetches nothing.

        Raises
        ------
        ValueError
            If more than one split is requested and ``split_ratios``
            is not given, naming ``split_ratios``.
        """
        requested = getattr(subset_config, "splits", None) or []
        if isinstance(requested, str):
            requested = [requested]
        reject_missing_ratios(
            requested, getattr(subset_config, "split_ratios", None)
        )

    @staticmethod
    def _reject_identity_range(subset_config: Any) -> None:
        """Refuse a request that names an identity range.

        ``start_id`` and ``end_id`` reach only the choice of archive,
        and nothing bounds what is extracted from the archives by
        them, so a request naming either is refused.

        Raises
        ------
        ValueError
            Naming ``num_identities`` as the way to select, since that
            is read where the identities are extracted.
        """
        named = [
            name
            for name in ("start_id", "end_id")
            if getattr(subset_config, name, None) is not None
        ]
        if not named:
            return
        raise ValueError(
            f"{' and '.join(named)} reach only the choice of archive, "
            f"not which identities are extracted. "
            f"Select with num_identities, which is read where the "
            f"identities are taken."
        )

    def _parse_subset_spec(self, subset_spec: Union[str, int]) -> int:
        """Return the subset ``subset_spec`` names."""
        return subset_number(subset_spec)

    @abstractmethod
    def _get_subset_attribute_name(self) -> str:
        """Return the attribute name for subset specification."""
        pass

    @abstractmethod
    def _get_urls_for_num_identities(
        self, num_identities: int, subset_urls: Dict[int, str]
    ) -> List[str]:
        """Get URLs needed to download a specific number of identities."""
        pass

    @abstractmethod
    def _get_urls_for_id_range(
        self, start_id: int, end_id: int, subset_urls: Dict[int, str]
    ) -> List[str]:
        """Get URLs needed for a specific identity range."""
        pass
