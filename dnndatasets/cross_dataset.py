"""
Cross-dataset category search and multi-dataset downloading.

This module provides utilities for finding categories across multiple datasets
and downloading them into a unified, multi-source dataset.
"""

import json
import shutil
import tempfile
import warnings
from dataclasses import dataclass
from difflib import SequenceMatcher
from importlib import import_module
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
from .registry import list_available_datasets, _global_registry
from .base import DownloadConfig
from .events import CATEGORY_COLUMN
from .naming import request_id, seed_entity


@dataclass
class CategoryMatch:
    """Represents a category match in a dataset.

    Attributes
    ----------
    dataset_name : str
        Name of the dataset (e.g., 'imagenet1k', 'food101')
    category_id : str
        Category identifier (synset, category name, etc.)
    category_name : str
        Human-readable category name
    match_score : float
        Similarity score (1.0 = exact match, < 1.0 = partial match)
    metadata : dict
        Additional category metadata
    """

    dataset_name: str
    category_id: str
    category_name: str
    match_score: float = 1.0
    metadata: Dict = None

    def __post_init__(self):
        """Set ``metadata`` to an empty dict when none was given."""
        if self.metadata is None:
            self.metadata = {}


MATCH_MODES = ("exact", "fuzzy", "semantic")

# Where a dataset's semantic groups are published, and the module the
# constant lives in. A group lists its members either by name, as
# Food-101 does, or by category id, as ImageNet-1K does; both are
# looked up.
SEMANTIC_GROUP_SOURCES = {
    "imagenet1k": (
        "dnndatasets.vision.imagenet1k_classes",
        "IMAGENET1K_SEMANTIC_CATEGORIES",
    ),
    "food101": (
        "dnndatasets.vision.food101",
        "FOOD101_SEMANTIC_CATEGORIES",
    ),
}


def search_categories(
    search_term: str,
    datasets: Optional[List[str]] = None,
    match_mode: str = "fuzzy",
    min_score: float = 0.6,
) -> Dict[str, List[CategoryMatch]]:
    """Search for categories across multiple datasets.

    Parameters
    ----------
    search_term : str
        Category to search for (e.g., 'car', 'face', 'dog')
    datasets : list of str, optional
        List of dataset names to search. If None, searches all available
        datasets.
    match_mode : str, default='fuzzy'
        Matching mode:
        - 'exact': Exact string match only
        - 'fuzzy': Fuzzy string matching (partial matches, plurals, etc.)
        - 'semantic': Matching against the dataset's semantic groups
    min_score : float, default=0.6
        Minimum similarity score for fuzzy matching (0.0 to 1.0)

    Returns
    -------
    dict
        Dictionary mapping dataset names to lists of CategoryMatch
        objects, each list ordered by descending score.

    Raises
    ------
    ValueError
        If ``match_mode`` is not one of 'exact', 'fuzzy' or 'semantic',
        or if a name in ``datasets`` is not registered.

    Warns
    -----
    UserWarning
        For each named dataset whose downloader cannot list categories;
        such a dataset is not searched.

    Examples
    --------
    >>> # Search for cars across all datasets
    >>> matches = search_categories('car')
    >>> for dataset, cats in matches.items():
    ...     print(f"{dataset}: {len(cats)} matches")
    ...     for cat in cats:
    ...         print(f"  - {cat.category_name} ({cat.category_id})")

    >>> # Search only in specific datasets
    >>> matches = search_categories('dog', datasets=['imagenet1k', 'food101'])

    >>> # Exact match only
    >>> matches = search_categories('goldfish', match_mode='exact')
    """
    _check_match_mode(match_mode)
    if datasets is None:
        datasets = list_available_datasets()
    return _search_datasets(
        datasets, search_term.lower(), match_mode, min_score
    )


def _check_match_mode(match_mode: str) -> None:
    """Raise ``ValueError`` when ``match_mode`` is not a known mode."""
    if match_mode not in MATCH_MODES:
        raise ValueError(
            f"Unknown match_mode: {match_mode!r}. "
            f"Expected one of {list(MATCH_MODES)}."
        )


def _search_datasets(
    datasets: List[str], term: str, match_mode: str, min_score: float
) -> Dict[str, List[CategoryMatch]]:
    """Search each dataset in turn, keeping those with a match.

    Parameters
    ----------
    datasets : list of str
        Registry names to search.
    term : str
        Lower-cased search term.
    match_mode : str
        One of ``MATCH_MODES``.
    min_score : float
        Lowest score a match is kept at.

    Returns
    -------
    dict
        Dataset name mapped to its matches, best score first.
    """
    results = {}

    for dataset_name in datasets:
        categories = _searchable_categories(dataset_name)
        if not categories:
            continue
        matches = _matches_in(
            dataset_name, categories, term, match_mode, min_score
        )
        if matches:
            results[dataset_name] = matches

    return results


def _searchable_categories(dataset_name: str) -> Dict:
    """Return a dataset's categories, warning when it lists none.

    Raises
    ------
    UnknownDatasetError
        If the name is not registered; it is also a ``ValueError``.
    """
    downloader_class = _global_registry.get_downloader(dataset_name)

    categories = _get_dataset_categories(downloader_class, dataset_name)
    if not categories:
        warnings.warn(
            f"{dataset_name} does not list its categories, so it was "
            f"not searched.",
            stacklevel=4,
        )
    return categories


def _matches_in(
    dataset_name: str,
    categories: Dict,
    term: str,
    match_mode: str,
    min_score: float,
) -> List[CategoryMatch]:
    """Return one dataset's matching categories, best score first."""
    matches = []
    for category_id, info in categories.items():
        name = info.get("name", category_id)
        score = _match_score(term, name.lower(), info, match_mode, min_score)
        if score < min_score:
            continue
        matches.append(
            CategoryMatch(
                dataset_name=dataset_name,
                category_id=category_id,
                category_name=name,
                match_score=score,
                metadata=info,
            )
        )

    matches.sort(key=lambda match: match.match_score, reverse=True)
    return matches


def _match_score(
    term: str, name: str, info: Dict, match_mode: str, min_score: float
) -> float:
    """Score one category name against the search term."""
    if match_mode == "exact":
        return 1.0 if term == name else 0.0
    if match_mode == "fuzzy":
        return _fuzzy_score(term, name, min_score)
    return _semantic_score(term, name, info.get("semantic_categories", []))


def _fuzzy_score(term: str, name: str, min_score: float) -> float:
    """Score a partial match, counting a plural as the singular."""
    if term in name or name in term:
        return 1.0

    score = SequenceMatcher(None, term, name).ratio()
    if score >= min_score:
        return score

    if term.endswith("s") and term[:-1] in name:
        return 0.95
    if name.endswith("s") and name[:-1] in term:
        return 0.95
    return score


def _semantic_score(term: str, name: str, groups: List[str]) -> float:
    """Score a match against the semantic groups a category is in."""
    if term in [group.lower() for group in groups]:
        return 0.9
    if term in name or name in term:
        return 1.0
    return SequenceMatcher(None, term, name).ratio()


def _get_dataset_categories(downloader_class, dataset_name: str) -> Dict:
    """Return the categories a downloader can name.

    Listing is asked for as a capability: a downloader names its
    categories through ``get_category_names``, which returns them in
    category-id order. A downloader without that method contributes
    nothing to a search, and a listing that fails raises.

    Parameters
    ----------
    downloader_class : type
        The registered downloader class.
    dataset_name : str
        Registry name, used to find the dataset's semantic groups.

    Returns
    -------
    dict
        Category identifier mapped to its name and semantic groups.
    """
    if not hasattr(downloader_class, "get_category_names"):
        return {}

    listed = downloader_class().get_category_names()
    groups = _semantic_groups(dataset_name)

    return {
        name: {
            "name": str(name).replace("_", " "),
            "semantic_categories": groups.get(
                name, groups.get(category_id, [])
            ),
            "category_name": name,
        }
        for category_id, name in enumerate(listed)
    }


def _semantic_groups(dataset_name: str) -> Dict:
    """Return the semantic groups each of a dataset's categories is in.

    A group lists its members under ``categories``, by name for
    Food-101 and by category id for ImageNet-1K, so the returned map is
    keyed by whichever the group used.
    """
    source = SEMANTIC_GROUP_SOURCES.get(dataset_name)
    if source is None:
        return {}

    module_name, constant = source
    membership: Dict = {}
    for group, info in getattr(import_module(module_name), constant).items():
        for member in info.get("categories", []):
            membership.setdefault(member, []).append(group)
    return membership


def print_category_search_results(results: Dict[str, List[CategoryMatch]]):
    """Print formatted category search results.

    Parameters
    ----------
    results : dict
        Results from search_categories()
    """
    if not results:
        print("No matches found.")
        return

    print(f"\nFound matches in {len(results)} dataset(s):\n")

    for dataset_name, matches in results.items():
        print(f"{dataset_name.upper()} ({len(matches)} matches):")
        print("-" * 70)

        for match in matches:
            score_str = f"{match.match_score:.2f}"
            semantic = match.metadata.get("semantic_categories", [])
            semantic_str = f" [{', '.join(semantic)}]" if semantic else ""

            print(
                f"  • {match.category_name:30s} (ID: {match.category_id}) "
                f"[score: {score_str}]{semantic_str}"
            )
        print()


class MultiDatasetDownloader:
    """Download and merge categories from multiple datasets.

    This class allows downloading specific categories from different datasets
    and merging them into a single unified dataset with proper BIDS structure.

    Parameters
    ----------
    data_dir : str or Path
        Output directory for the merged dataset
    dataset_prefix : str, default='ds'
        Prefix for the dataset directory name
    show_progress : bool, default=True
        Show progress bars during download
    verbose : bool, default=True
        Print progress messages, and ask each source download for
        verbose output. With False nothing is printed.

    Examples
    --------
    >>> # Download 'car' categories from multiple datasets
    >>> downloader = MultiDatasetDownloader(data_dir='./data')
    >>>
    >>> # Search for car categories
    >>> matches = search_categories('car')
    >>>
    >>> # Add categories to download
    >>> for dataset, cats in matches.items():
    ...     for cat in cats[:5]:  # Top 5 matches per dataset
    ...         downloader.add_category(dataset, cat.category_id)
    >>>
    >>> # Download all
    >>> result = downloader.download()
    """

    def __init__(
        self,
        data_dir: Union[str, Path],
        dataset_prefix: str = "ds",
        show_progress: bool = True,
        verbose: bool = True,
    ):
        """Set the output directory, the dataset prefix, the progress
        and verbosity settings, with no categories queued and no
        results.
        """
        self.data_dir = Path(data_dir)
        self.dataset_prefix = dataset_prefix
        self.show_progress = show_progress
        self.verbose = verbose

        # Temporary directory of the current run, holding the source
        # downloads until they are merged.
        self._run_dir: Optional[Path] = None

        # Categories to download: {dataset_name: [category_ids]}
        self.categories_to_download: Dict[str, List[str]] = {}

        # Downloaded results: {dataset_name: result_dict}
        self.download_results: Dict[str, Dict] = {}

    def add_category(self, dataset_name: str, category_id: str):
        """Add a category to download from a specific dataset.

        Parameters
        ----------
        dataset_name : str
            Name of the dataset (e.g., 'imagenet1k', 'food101')
        category_id : str
            Category identifier (synset ID, category name, etc.)
        """
        if dataset_name not in self.categories_to_download:
            self.categories_to_download[dataset_name] = []

        if category_id not in self.categories_to_download[dataset_name]:
            self.categories_to_download[dataset_name].append(category_id)

    def _log(self, message: str) -> None:
        """Print ``message`` when verbose output is on."""
        if self.verbose:
            print(message)

    def add_search_results(
        self,
        search_results: Dict[str, List[CategoryMatch]],
        max_per_dataset: Optional[int] = None,
    ):
        """Add categories from search results.

        Parameters
        ----------
        search_results : dict
            Results from search_categories()
        max_per_dataset : int, optional
            Maximum number of categories to add per dataset
        """
        for dataset_name, matches in search_results.items():
            matches_to_add = (
                matches[:max_per_dataset] if max_per_dataset else matches
            )
            for match in matches_to_add:
                self.add_category(dataset_name, match.category_id)

    def download(
        self,
        splits: Union[str, List[str]] = "train",
        files_per_category: Optional[int] = None,
        random_seed: int = 42,
    ) -> Dict:
        """Download all added categories and merge into unified dataset.

        Parameters
        ----------
        splits : str or list of str, default='train'
            Which splits to download ('train', 'test', 'validation')
        files_per_category : int, optional
            Limit number of files per category
        random_seed : int, default=42
            Random seed for reproducibility

        Returns
        -------
        dict
            Dictionary containing:
            - 'dataset_dir': Path to the merged dataset
            - 'source_datasets': List of source dataset names
            - 'total_categories': Total number of categories
            - 'total_files': Total number of files
            - 'events_files': Paths to events files

        Raises
        ------
        ValueError
            If no categories were added with ``add_category`` or
            ``add_search_results``, or a source events file has no
            ``category`` column.
        FileNotFoundError
            If a source dataset has no events file for a requested
            split, or lists a stimulus that is not on disk.
        """
        if not self.categories_to_download:
            raise ValueError(
                "No categories added. Use add_category() or "
                "add_search_results() first."
            )

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._run_dir = Path(
            tempfile.mkdtemp(prefix="_merge-", dir=self.data_dir)
        )
        self._download_each_dataset(splits, files_per_category, random_seed)

        self._log(f"\n{'='*70}")
        self._log("Merging datasets...")
        self._log(f"{'='*70}")

        request = self._merge_request(splits, files_per_category, random_seed)
        return self._merge_datasets(splits, request)

    def _merge_request(
        self,
        splits: Union[str, List[str]],
        files_per_category: Optional[int],
        random_seed: int,
    ) -> Dict:
        """What a merge was asked for: the categories queued from each
        dataset, the splits, the files per category and the seed."""
        return {
            "datasets": {
                name: list(categories)
                for name, categories in self.categories_to_download.items()
            },
            "splits": [splits] if isinstance(splits, str) else list(splits),
            "files_per_category": files_per_category,
            "random_seed": random_seed,
        }

    def _download_each_dataset(
        self,
        splits: Union[str, List[str]],
        files_per_category: Optional[int],
        random_seed: int,
    ) -> None:
        """Download the queued categories of every source dataset.

        Each result is stored in ``download_results`` under its dataset.
        """
        self._log(
            f"Downloading from {len(self.categories_to_download)} "
            "dataset(s)..."
        )

        for dataset_name, category_ids in self.categories_to_download.items():
            self._log(f"\n{'='*70}")
            self._log(
                f"Downloading {len(category_ids)} categories "
                f"from {dataset_name}"
            )
            self._log(f"{'='*70}")

            result = self._download_from_dataset(
                dataset_name,
                category_ids,
                splits,
                files_per_category,
                random_seed,
            )

            self.download_results[dataset_name] = result

    def _download_from_dataset(
        self,
        dataset_name: str,
        category_ids: List[str],
        splits: Union[str, List[str]],
        files_per_category: Optional[int],
        random_seed: int,
    ) -> Dict:
        """Download categories from a single dataset."""
        from .registry import create_dataset_downloader

        # Create appropriate subset config for each dataset
        if dataset_name == "imagenet1k":
            from .vision.imagenet1k import ImageNet1KSubsetConfig

            subset_config = ImageNet1KSubsetConfig(
                categories=category_ids,
                splits=splits,
                files_per_category=files_per_category,
                random_seed=random_seed,
                streaming=True,
            )
        elif dataset_name == "food101":
            from .vision.food101 import Food101SubsetConfig

            subset_config = Food101SubsetConfig(
                categories=category_ids,
                splits=splits,
                files_per_category=files_per_category,
                random_seed=random_seed,
                streaming=True,
            )
        else:
            raise NotImplementedError(
                "Multi-dataset download not yet supported "
                f"for {dataset_name}"
            )

        config = DownloadConfig(
            data_dir=self._run_dir / dataset_name,
            subset_config=subset_config,
            show_progress=self.show_progress,
            verbose=self.verbose,
        )

        # Download
        downloader = create_dataset_downloader(dataset_name, config=config)
        result = downloader.download()

        return result

    def _write_merged_events(
        self,
        all_events,
        events_files,
        merged_dir,
        splits,
    ):
        """Write one events file per split of the merged dataset."""
        for split in splits:
            if all_events[split]:
                # Sort by identity_folder (maintains class sorting)
                events_df = pd.DataFrame(all_events[split])
                events_df = events_df.sort_values("identity_folder")

                # Save events file
                events_path = merged_dir / f"events_{split}.tsv"
                events_df.to_csv(events_path, sep="\t", index=False)
                events_files[split] = str(events_path)

                self._log(
                    f"  Created {events_path.name} with "
                    f"{len(events_df)} entries"
                )

    def _copy_dataset_stimuli(
        self,
        all_events,
        dataset_names,
        splits,
        stimuli_dir,
    ):
        """Copy each dataset's selected categories into the merged tree.

        Each merged category, a (dataset, category) pair, receives one
        label, the same in every split, numbered in the order the
        categories are first met. The events files of every source are
        read and checked before the first stimulus is copied.

        Returns
        -------
        int
            The number of stimuli copied.

        Raises
        ------
        FileNotFoundError
            If a source dataset has no events file for a split, or a
            stimulus it lists is not on disk.
        ValueError
            If a source events file has no ``category`` column.
        """
        total_files = 0
        labels: Dict[str, int] = {}
        sources = self._read_sources(dataset_names, splits)
        for dataset_name, (source_dir, events_by_split) in sources.items():
            self._log(f"Merging {dataset_name}...")

            for split, events in events_by_split.items():
                for _, row in events.iterrows():
                    target_category = (
                        f"{dataset_name}_{row['identity_folder']}"
                    )
                    label = labels.setdefault(target_category, len(labels))
                    source_stim = source_dir / row["stim_file"]
                    _copy_stimulus(source_stim, stimuli_dir / target_category)
                    all_events[split].append(
                        _merged_event_entry(
                            row,
                            source_stim,
                            dataset_name,
                            target_category,
                            label,
                            split,
                        )
                    )
                    total_files += 1
        return total_files

    def _read_sources(
        self, dataset_names: List[str], splits: List[str]
    ) -> Dict[str, Tuple[Path, Dict[str, pd.DataFrame]]]:
        """Each source's directory and its events table per split.

        Raises
        ------
        FileNotFoundError
            If a source dataset has no events file for a split.
        ValueError
            If a source events file has no ``category`` column.
        """
        sources = {}
        for dataset_name in dataset_names:
            source_dir = Path(
                self.download_results[dataset_name]["dataset_dir"]
            )
            sources[dataset_name] = (
                source_dir,
                {
                    split: _read_source_events(dataset_name, source_dir, split)
                    for split in splits
                },
            )
        return sources

    def _merge_datasets(
        self, splits: Union[str, List[str]], request: Dict
    ) -> Dict:
        """Merge downloaded datasets into unified structure.

        The merged set's name ends with the seed and the id of
        ``request``, as :meth:`_merge_request` states it.
        """
        if isinstance(splits, str):
            splits = [splits]

        # Create merged dataset directory name
        dataset_names = sorted(self.download_results.keys())
        merged_name = "".join(
            [name.capitalize().replace("_", "") for name in dataset_names]
        )

        total_categories = sum(
            len(self.categories_to_download[ds]) for ds in dataset_names
        )

        parts = [
            f"{self.dataset_prefix}-{merged_name}",
            f"cat-{total_categories}",
        ]
        if request["random_seed"] is not None:
            parts.append(seed_entity(request["random_seed"]))
        parts.append(request_id(request))
        dataset_dir_name = "_".join(parts)
        merged_dir = self.data_dir / dataset_dir_name
        merged_dir.mkdir(parents=True, exist_ok=True)

        self._log(f"Creating merged dataset: {merged_dir}")

        # Create stimuli directory
        stimuli_dir = merged_dir / "stimuli"
        stimuli_dir.mkdir(exist_ok=True)

        # Merge events from all datasets
        all_events = {split: [] for split in splits}

        total_files = self._copy_dataset_stimuli(
            all_events, dataset_names, splits, stimuli_dir
        )

        # Create events files for merged dataset
        events_files = {}
        self._write_merged_events(all_events, events_files, merged_dir, splits)

        _write_merged_description(
            merged_dir, merged_name, dataset_names, total_categories
        )
        self._remove_temp_dir()

        self._log("\n✓ Merge complete!")
        self._log(f"  Total categories: {total_categories}")
        self._log(f"  Total files: {total_files}")
        self._log(f"  Location: {merged_dir}")

        return {
            "dataset_dir": str(merged_dir),
            "source_datasets": dataset_names,
            "total_categories": total_categories,
            "total_files": total_files,
            "events_files": events_files,
        }

    def _remove_temp_dir(self) -> None:
        """Delete the temporary directory this run downloaded into.

        Only the directory created by the current call to
        :meth:`download` is removed.
        """
        if self._run_dir is not None and self._run_dir.exists():
            shutil.rmtree(self._run_dir)
        self._run_dir = None


def _read_source_events(
    dataset_name: str, source_dir: Path, split: str
) -> pd.DataFrame:
    """Read one source dataset's events file for a split.

    Raises
    ------
    FileNotFoundError
        If the source dataset has no events file for the split.
    ValueError
        If the events file has no ``category`` column.
    """
    events_file = source_dir / f"events_{split}.tsv"
    if not events_file.exists():
        raise FileNotFoundError(
            f"{dataset_name} has no events file for split "
            f"{split!r}: {events_file}"
        )
    events = pd.read_csv(events_file, sep="\t")
    if CATEGORY_COLUMN not in events.columns:
        raise ValueError(
            f"The {CATEGORY_COLUMN!r} column is missing from "
            f"{dataset_name}'s {events_file.name} in {source_dir}; a "
            f"merged set records the category of every stimulus there."
        )
    return events


def _copy_stimulus(source_stim: Path, target_dir: Path) -> None:
    """Copy one stimulus into its merged category directory.

    Raises
    ------
    FileNotFoundError
        If the source stimulus is not on disk.
    """
    if not source_stim.is_file():
        raise FileNotFoundError(
            f"source stimulus listed in the events file is not on "
            f"disk: {source_stim}"
        )
    target_dir.mkdir(exist_ok=True)
    shutil.copy2(source_stim, target_dir / source_stim.name)


def _merged_event_entry(
    row: pd.Series,
    source_stim: Path,
    dataset_name: str,
    target_category: str,
    label: int,
    split: str,
) -> Dict:
    """Build the merged dataset's event row for one source row."""
    event_entry = {
        "identity_folder": target_category,
        "label": label,
        "split": split,
        "identifier": row.get("identifier", ""),
        "image": Path(source_stim).name,
        "database": dataset_name,
        "stim_file": (
            f"stimuli/{target_category}/" f"{Path(source_stim).name}"
        ),
        "source_dataset": dataset_name,
        "source_category": row["identity_folder"],
    }

    # Add optional columns if present
    if "synset_id" in row:
        event_entry["synset_id"] = row["synset_id"]
    event_entry[CATEGORY_COLUMN] = row[CATEGORY_COLUMN]

    return event_entry


def _write_merged_description(
    merged_dir: Path,
    merged_name: str,
    dataset_names: List[str],
    total_categories: int,
) -> None:
    """Write ``dataset_description.json`` of the merged dataset."""
    description = {
        "Name": merged_name,
        "DatasetType": "raw",
        "Description": f'Merged dataset from {", ".join(dataset_names)}',
        "SourceDatasets": dataset_names,
        "TotalCategories": total_categories,
    }

    desc_path = merged_dir / "dataset_description.json"
    with open(desc_path, "w") as f:
        json.dump(description, f, indent=2)
