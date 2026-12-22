"""
ImageNet1K dataset downloader with support for Hugging Face datasets.

This module downloads and organizes ImageNet1K datasets from Hugging
Face, with options for:
- Bulk or streaming downloads
- Split selection (train, validation, test, or combinations)
- Category/class selection with exclusions
- Files per category limits
"""

import warnings
import time
import random
from pathlib import Path
from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass

from ..base import (
    BaseDatasetDownloader,
    DownloadConfig,
    DatasetInfo,
    SubsetConfig,
    apply_config_options,
    apply_streaming,
    category_count,
    listed_categories,
    require_choice,
    require_matching_count,
    require_positive,
)

from ..access import AccessRequirement
from . import wordnet
from .categories import category_ids
from ..provenance import generated_by, subset_info
from ..quotas import split_file_limits
from ..exclusion import excluded_positions
from ..naming import entity_value, group_entity, split_entity
from ..selection import positions_to_read
from ..sources import source_version
from .imagenet1k_classes import (
    IMAGENET1K_SEMANTIC_CATEGORIES,
    IMAGENET1K_SYNSETS,
    SYNSET_TO_CATEGORY_ID,
)


def looks_like_a_synset(entry):
    """Report whether a string has the shape of a WordNet synset."""
    return (
        isinstance(entry, str)
        and len(entry) == 9
        and entry.startswith("n")
        and entry[1:].isdigit()
    )


def resolve_synsets(entries):
    """Replace each WordNet synset with the category it identifies.

    Entries that are not synsets are returned untouched, to be read as
    class names or as identifiers.

    Raises
    ------
    ValueError
        If an entry has the shape of a synset but ImageNet-1K does not
        use it. Reporting it here keeps an unusable selection from
        reaching the hub as a lookup of class names.
    """
    resolved = []
    for entry in entries:
        if looks_like_a_synset(entry) and entry not in SYNSET_TO_CATEGORY_ID:
            raise ValueError(
                f"'{entry}' is not one of the 1000 WordNet synsets "
                f"ImageNet-1K uses."
            )
        resolved.append(
            SYNSET_TO_CATEGORY_ID.get(entry, entry)
            if isinstance(entry, str)
            else entry
        )
    return resolved


# The splits ImageNet-1K publishes.
IMAGENET1K_SPLITS = ("train", "validation", "test")

# ImageNet-1K numbers its categories 0-999.
IMAGENET1K_MAX_CATEGORY_ID = 999

#: The authors of the paper the dataset asks to be cited,
#: Russakovsky et al., IJCV 2015, in its order.
IMAGENET1K_AUTHORS = (
    "Olga Russakovsky",
    "Jia Deng",
    "Hao Su",
    "Jonathan Krause",
    "Sanjeev Satheesh",
    "Sean Ma",
    "Zhiheng Huang",
    "Andrej Karpathy",
    "Aditya Khosla",
    "Michael Bernstein",
    "Alexander C. Berg",
    "Li Fei-Fei",
)

#: The splits read when a configuration names none.
IMAGENET1K_DEFAULT_SPLITS = ("train",)

#: The number of categories selected when a configuration counts
#: them and gives no count.
IMAGENET1K_DEFAULT_CATEGORIES = 30

#: The files per category ``get_imagenet1k_config`` takes when it
#: counts the categories and is given no limit.
IMAGENET1K_DEFAULT_FILES_PER_CATEGORY = 72


# What each column of the events files means. The same nine
# columns for every split, so this describes the format of every
# download.
#: The Hugging Face dataset repository the images come from, and
#: the same repository the vendored synsets were taken from.
REPO_ID = "ILSVRC/imagenet-1k"

#: How classes can be chosen: by position, by seeded draw, or by
#: walking the WordNet hierarchy beneath a node.
CATEGORY_SELECTION_MODES = (
    "sequential",
    "random",
    "depth_first",
    "breadth_first",
)

_EVENTS_COLUMN_METADATA = {
    "source_ref": {
        "Description": (
            "Where this item is in the source, in the form this "
            "dataset's source_ref_form names"
        ),
        "LongName": "Source Reference",
    },
    "identifier": {
        "Description": (
            "Position of the image in the split the source "
            "published, counted from zero"
        ),
        "LongName": "Source Position",
    },
    "image": {
        "Description": ("Image filename within the category folder"),
        "LongName": "Image Filename",
    },
    "database": {
        "Description": ("Name of the source database (ImageNet1K)"),
        "LongName": "Source Database",
    },
    "stim_file": {
        "Description": (
            "Relative path to the stimulus image file from " "dataset root"
        ),
        "LongName": "Stimulus File Path",
    },
    "split": {
        "Description": "Dataset split (train/validation/test)",
        "LongName": "Dataset Split",
    },
    "identity_folder": {
        "Description": ("Category folder name in format class_NNNN"),
        "LongName": "Category Folder",
    },
    "label": {
        "Description": (
            "Numeric class label (0-999) corresponding to " "ImageNet category"
        ),
        "LongName": "Class Label",
    },
    "synset_id": {
        "Description": (
            "WordNet synset ID for the category " "(e.g., n01440764)"
        ),
        "LongName": "WordNet Synset ID",
    },
    "category": {
        "Description": ("Human-readable class name from ImageNet taxonomy"),
        "LongName": "Category",
    },
}


def _category_names(selected_categories, class_names):
    """The names of the selected categories, in the order requested.

    ``class_names`` is indexed by the label a dataset row carries, the
    same way the per-sample loop names each image.

    Raises
    ------
    ValueError
        If a category is outside the labels ``class_names`` covers.
    """
    outside = [
        category
        for category in selected_categories
        if not 0 <= category < len(class_names)
    ]
    if outside:
        raise ValueError(
            f"categories {outside} are outside the {len(class_names)} "
            f"published ImageNet-1K labels (0 to {len(class_names) - 1})"
        )
    return [class_names[category] for category in selected_categories]


def _download_result(dataset_dir, total_downloaded, skipped, plan, splits):
    """Return what a download reports, naming the categories.

    Raises
    ------
    ValueError
        If a selected category is outside the published labels.
    """
    return {
        "dataset_dir": str(dataset_dir),
        "num_images": total_downloaded,
        "skipped_entries": skipped,
        "num_categories": len(plan.selected_categories),
        "categories": _category_names(
            plan.selected_categories, plan.class_names
        ),
        "splits": splits,
    }


@dataclass(frozen=True)
class _SplitPlan:
    """What a request asks of every split of a download.

    Gathered into one object because the per-split work threaded these
    through a dozen parameters, which is what kept the loop inside it
    from having a name of its own: extracting it needed sixteen.
    """

    selected_categories: Optional[List[int]]
    files_per_category: Optional[int]
    split_file_limits: Dict[str, int]
    random_seed: Optional[int]
    total_files: Optional[int]
    streaming: bool
    cache_dir: Path
    stimuli_dir: Path
    class_names: List[str]
    synset_ids: List[str]


def _complete_categories(selected_categories, category_counts, target):
    """The selected categories that have reached ``target`` images.

    Order follows the selection.
    """
    return [
        category
        for category in selected_categories
        if category_counts.get(category, 0) >= target
    ]


def _passes_over(
    idx, label, plan, category_counts, split_limit, drawn, excluded
):
    """Whether the sample at ``idx`` is left unwritten.

    It is when its class is not selected, its position is excluded, it
    was not drawn, or, with no draw, its class has reached the limit.
    """
    # Skip if category not selected
    if plan.selected_categories and label not in plan.selected_categories:
        return True

    if idx in excluded:
        return True

    # A materialised split was drawn from before reading
    # began, so the position decides. A stream counts entries
    # as it passes them.
    if drawn is not None:
        return idx not in drawn
    if split_limit:
        # Skip this category if we already have enough
        return category_counts.get(label, 0) >= split_limit
    return False


def _counted_categories(subset_config, excluded=frozenset()):
    """Select ``num_categories`` IDs, at random or from 0 upwards.

    IDs in ``excluded`` are never selected. A random selection draws
    from a generator seeded with ``random_seed`` when one is given; the
    global ``random`` state is left as it was.

    Raises
    ------
    ValueError
        If ``num_categories`` is outside 1 to 1000, or more than the
        IDs left outside ``excluded``.
    """
    num_categories = category_count(
        subset_config.num_categories,
        IMAGENET1K_DEFAULT_CATEGORIES,
        IMAGENET1K_MAX_CATEGORY_ID + 1,
    )
    candidates = [
        class_id
        for class_id in range(IMAGENET1K_MAX_CATEGORY_ID + 1)
        if class_id not in excluded
    ]
    if num_categories > len(candidates):
        raise ValueError(
            f"num_categories={num_categories} cannot be met: "
            f"{len(candidates)} categories remain outside "
            f"{subset_config.exclude_existing_dataset}"
        )

    if subset_config.category_selection_mode == "random":
        # Random selection with optional seed for reproducibility
        seed = getattr(subset_config, "random_seed", None)
        generator = random.Random(seed)
        return sorted(generator.sample(candidates, num_categories))
    # Sequential selection: the lowest IDs left
    return candidates[:num_categories]


def _refuse_excluded_listed(selected, excluded, existing_dataset):
    """Refuse a listed class that an existing set holds.

    Raises
    ------
    ValueError
        Naming every listed category ID ``excluded`` holds.
    """
    held = sorted(set(selected) & set(excluded))
    if held:
        raise ValueError(
            f"categories {held} are listed, and {existing_dataset} "
            f"already holds them. Remove them from the list, or leave "
            f"exclude_existing_dataset unset."
        )


def _class_paths_from_rows(df):
    """Map each of the first 1000 row indices to its root-to-leaf path.

    A path stops at the first empty level; rows with no levels are
    left out.
    """
    import pandas as pd

    class_paths = {}
    for row_idx, row in df.iterrows():
        # The ImageNet class ID is the row index (0-based)
        class_id = row_idx
        if class_id >= 1000:  # Only process first 1000 classes
            break

        # Extract the complete hierarchy path for this class
        path = []
        for level in range(1, 21):  # Up to 20 levels
            cat_col = f"category_level-{level}"
            if (
                cat_col in row
                and pd.notna(row[cat_col])
                and str(row[cat_col]).strip()
            ):
                path.append(str(row[cat_col]).strip())
            else:
                break  # Stop at first empty level

        # Store the path for this class ID
        if path:
            class_paths[class_id] = [path]
    return class_paths


def _normalised_name(name):
    """Return ``name`` lower-cased, underscores read as spaces.

    WordNet writes ``red_fox`` where the dataset writes ``red fox``;
    both normalise to ``red fox``.
    """
    return " ".join(str(name).lower().replace("_", " ").split())


def _class_ids_named(class_mapping, category_names):
    """Return the class IDs one of whose names is a category name.

    A class name lists synonyms separated by commas, and each synonym
    is compared whole with each category name, ignoring case and
    reading underscores as spaces.
    """
    wanted = {_normalised_name(name) for name in category_names}
    return [
        class_id
        for class_id, class_name in class_mapping.items()
        if wanted & {_normalised_name(part) for part in class_name.split(",")}
    ]


def _reject_unmatched_categories(category_names, class_mapping, class_paths):
    """Refuse category names under which no class lies.

    Raises
    ------
    ValueError
        If a name matches no class name and no node on any class's
        hierarchy path.
    """
    unmatched = [
        name
        for name in category_names
        if not _class_ids_named(class_mapping, [name])
        and not _class_ids_below([name], class_paths)
    ]
    if unmatched:
        raise ValueError(
            f"no ImageNet-1K class lies under {unmatched}: each name "
            f"must be a class name or a WordNet node on a class's path"
        )


def _class_ids_below(category_names, class_paths):
    """Return the class IDs whose hierarchy path passes a category.

    A path passes a category when one of its nodes is the category's
    name, compared whole, ignoring case and reading underscores as
    spaces. A class's own node ends its path, so naming a class's
    WordNet node selects that class.
    """
    wanted = {_normalised_name(name) for name in category_names}
    return [
        class_id
        for class_id, paths in class_paths.items()
        if any(
            wanted & {_normalised_name(node) for node in path}
            for path in paths
        )
    ]


def _category_ids_in_split(split_dir, dataset_dir):
    """Return the IDs of the ``class_NNNN`` directories in a split.

    Raises
    ------
    ValueError
        If a ``class_`` directory does not end in a category id.
    """
    found = []
    for cat_dir in sorted(split_dir.iterdir()):
        if not cat_dir.is_dir():
            continue
        if not cat_dir.name.startswith("class_"):
            continue
        identifier = cat_dir.name.split("_", 1)[1]
        if not identifier.isdigit():
            raise ValueError(
                f"{cat_dir} is named like a category directory "
                f"but {identifier!r} is not a category id; the "
                f"set at {dataset_dir} cannot be excluded "
                f"without knowing what is in it."
            )
        found.append(int(identifier))
    return found


def _wordnet_descendants(hierarchy, cat, max_depth, current_depth=0):
    """Return the subtree below ``cat``, at most ``max_depth`` deep.

    Each child maps to its description, level, class count, depth below
    the starting category and its own subtree under ``children``.
    """
    descendants = {}

    if max_depth is not None and current_depth >= max_depth:
        return descendants

    if cat in hierarchy["parent_child_map"]:
        for child in hierarchy["parent_child_map"][cat]:
            child_info = hierarchy["category_info"][child]
            descendants[child] = {
                "description": child_info["description"],
                "level": child_info["level"],
                "num_classes": child_info["num_classes"],
                "depth_from_root": current_depth + 1,
                "children": _wordnet_descendants(
                    hierarchy, child, max_depth, current_depth + 1
                ),
            }

    return descendants


def _wordnet_ancestry(hierarchy, category_name):
    """Return the ancestors of a category, root first."""
    ancestry_path = []
    current = category_name
    while current in hierarchy["child_parent_map"]:
        current = hierarchy["child_parent_map"][current]
        ancestry_path.insert(0, current)
    return ancestry_path


def _wordnet_direct_children(hierarchy, category_name):
    """Return name, description, level and class count of each child."""
    children = []
    if category_name in hierarchy["parent_child_map"]:
        for child in hierarchy["parent_child_map"][category_name]:
            child_info = hierarchy["category_info"][child]
            children.append(
                {
                    "name": child,
                    "description": child_info["description"],
                    "level": child_info["level"],
                    "num_classes": child_info["num_classes"],
                }
            )
    return children


def _count_descendants(descendants):
    """Return how many nodes the subtree below ``descendants`` holds."""
    count = len(descendants)
    for child_desc in descendants.values():
        count += _count_descendants(child_desc["children"])
    return count


def _draw_across_branches(candidate_classes, num_classes, random_seed):
    """Draw classes branch by branch below the parent category.

    Candidates are grouped by the parent's child on their path; each
    draw picks a branch at random, then a class from it. The draws come
    from a generator seeded with ``random_seed`` when one is given; the
    global ``random`` state is left as it was.
    """
    # Group by immediate child of parent category
    child_groups = {}
    for class_id, path, parent_idx in candidate_classes:
        if parent_idx + 1 < len(path):
            child = path[parent_idx + 1]
            if child not in child_groups:
                child_groups[child] = []
            child_groups[child].append(class_id)

    # Select from each child group to minimize overlap
    children = list(child_groups.keys())
    generator = random.Random(random_seed)

    selected_classes = []
    while len(selected_classes) < num_classes and children:
        child = generator.choice(children)
        if child_groups[child]:
            selected_classes.append(
                child_groups[child].pop(
                    generator.randint(0, len(child_groups[child]) - 1)
                )
            )
        if not child_groups[child]:
            children.remove(child)
    return selected_classes


def _draw_at_random(candidate_classes, num_classes, random_seed):
    """Draw up to ``num_classes`` candidates without replacement.

    The draw comes from a generator seeded with ``random_seed`` when
    one is given; the global ``random`` state is left as it was.
    """
    return random.Random(random_seed).sample(
        [class_id for class_id, _, _ in candidate_classes],
        min(num_classes, len(candidate_classes)),
    )


def _require_wordnet_node(hierarchy, parent_category):
    """Check that the hierarchy holds ``parent_category``.

    Raises
    ------
    ValueError
        If the category is not in the hierarchy.
    """
    if parent_category not in hierarchy["category_info"]:
        available = list(hierarchy["category_info"].keys())[:10]
        raise ValueError(
            f"Category '{parent_category}' not found. "
            f"Available categories include: {available}..."
        )


def _require_known_exclusions(hierarchy, exclude_categories):
    """Check that every excluded category is in the hierarchy.

    Raises
    ------
    ValueError
        If an excluded category names no node in the hierarchy.
    """
    unknown = [
        name
        for name in exclude_categories
        if name not in hierarchy["category_info"]
    ]
    if unknown:
        raise ValueError(
            f"exclude_categories names {unknown}, which match no "
            f"category in the WordNet hierarchy and so exclude nothing."
        )


def _wordnet_subset_config(
    selected_ids,
    query,
    num_classes,
    files_per_category,
    selection_mode,
    random_seed,
    splits,
    split_ratios,
    streaming,
    exclude_existing_dataset,
):
    """Return the subset configuration a WordNet selection resolved to.

    ``query`` holds the node and its depth, exclusion and overlap
    settings, recorded under the same field names.
    """
    return ImageNet1KSubsetConfig(
        category_ids=selected_ids,
        # What was asked for, beside what it resolved to. The
        # resolved list implies the count, but a record describes
        # the specification, not only its answer.
        num_categories=num_classes,
        files_per_category=files_per_category,
        # Left as given: unset splits are resolved from
        # split_ratios, so ratios naming a split cause it to be
        # downloaded.
        splits=splits,
        split_ratios=split_ratios,
        streaming=streaming,
        category_selection_mode=selection_mode,
        random_seed=random_seed,
        exclude_existing_dataset=exclude_existing_dataset,
        **query,
    )


def _semantic_hierarchy():
    """Return the parent and children of each semantic group."""
    return {
        # Top level
        "animate": {"parent": None, "children": ["animals", "plants"]},
        "inanimate": {"parent": None, "children": ["objects", "scenes"]},
        # Second level
        "animals": {
            "parent": "animate",
            "children": ["mammals", "birds", "fish", "insects"],
        },
        "plants": {"parent": "animate", "children": []},
        "objects": {
            "parent": "inanimate",
            "children": ["tools", "vehicles", "furniture"],
        },
        "scenes": {
            "parent": "inanimate",
            "children": ["buildings", "food"],
        },
        # Third level
        "mammals": {"parent": "animals", "children": []},
        "birds": {"parent": "animals", "children": []},
        "fish": {"parent": "animals", "children": []},
        "insects": {"parent": "animals", "children": []},
        "tools": {"parent": "objects", "children": []},
        "vehicles": {"parent": "objects", "children": []},
        "furniture": {"parent": "objects", "children": []},
        "buildings": {"parent": "scenes", "children": []},
        "food": {"parent": "scenes", "children": []},
    }


def _imagenet1k_info():
    """Return the catalogue entry describing ImageNet-1K."""
    return DatasetInfo(
        name="imagenet1k",
        description=(
            "ImageNet Large Scale Visual Recognition Challenge 2012: "
            "1000 object categories, 1.28M training images, "
            "50K validation images, 100K test images"
        ),
        license="ImageNet Terms of Access (Non-commercial research only)",
        license_id="custom",
        license_url=("https://www.image-net.org/download.php"),
        homepage="https://image-net.org/",
        citation=(
            "Russakovsky et al. ImageNet Large Scale Visual "
            "Recognition Challenge. IJCV 2015"
        ),
        size_gb=150.0,
        num_samples=1431167,
        num_classes=1000,
        modality="image",
        repo_id=REPO_ID,
        source_urls=("https://huggingface.co/datasets/ILSVRC/imagenet-1k",),
        source_ref_form="split-position",
        retrieval_modes=("stream", "bulk"),
        tasks=["image-classification"],
        tags=["imagenet", "ilsvrc", "object-recognition", "benchmark"],
        has_predefined_splits=True,
        available_splits=list(IMAGENET1K_SPLITS),
        access=AccessRequirement(
            credential="auth_token",
            obtain_url="https://huggingface.co/datasets/ILSVRC/imagenet-1k",
            instructions=(
                "Accept the terms on the dataset page while logged in "
                "to Hugging Face, and create an access token. Pass it as "
                "DownloadConfig(auth_token=...), or set it as HF_TOKEN "
                "in the environment, which is read when auth_token is "
                "unset."
            ),
        ),
    )


@dataclass
class ImageNet1KSubsetConfig(SubsetConfig):
    """
    Subset configuration for ImageNet1K.

    Attributes:
        splits: Which splits to download ('train', 'validation', 'test',
                or list like ['train', 'validation'])
        num_categories: Number of categories to download (1-1000);
                30 when unset and no categories are listed. Given
                beside a list of categories, it must equal their
                number.
        categories: Specific category indices or names to download
        files_per_category: Max files per category PER SPLIT (None = all).
                By default, the same limit applies to each split:
                files_per_category=10 with
                splits=['train', 'validation'] downloads 10 train
                and 10 validation images per category. With
                split_ratios, the limit is divided between the
                splits: split_ratios={'train': 0.7,
                'validation': 0.3} downloads 7 train and 3
                validation images per category.
        split_ratios: Optional dict to distribute files_per_category
                across splits. Keys are split names, values are ratios
                (should sum to ~1.0). If not provided, files_per_category
                applies to each split independently.
        total_files: Total number of files to download (None = all)
        streaming: Use streaming mode (memory efficient)
    """

    splits: Optional[Union[str, List[str]]] = None
    num_categories: Optional[int] = None
    categories: Optional[Union[List[int], List[str]]] = None
    files_per_category: Optional[int] = None
    total_files: Optional[int] = None
    # Three states, not two: True asks for streaming, False asks
    # for a materialised split, and None leaves the mode to the
    # source's own first choice. A plain bool cannot tell an explicit
    # refusal from an unset flag.
    streaming: Optional[bool] = None
    split_ratios: Optional[Dict[str, float]] = None
    category_selection_mode: str = "sequential"  # "sequential" or "random"
    category_ids: Optional[List[int]] = None  # Specific category IDs (0-999)
    # The hierarchy query that produced category_ids, kept so that a
    # stimulus set can record how its classes were chosen.
    parent_category: Optional[str] = None
    max_depth: Optional[int] = None
    exclude_categories: Optional[List[str]] = None
    exclude_content_types: Optional[List[str]] = None
    minimize_overlap: Optional[bool] = None
    exclude_existing_dataset: Optional[str] = None
    category_names: Optional[List[str]] = None  # Specific category names
    semantic_categories: Optional[List[str]] = None  # Semantic groups
    random_seed: Optional[int] = (
        None  # Seed for reproducible random category selection
    )

    def __post_init__(self) -> None:
        """Normalise the split fields and check the request.

        Raises
        ------
        ValueError
            If ``category_selection_mode`` names a mode this dataset
            does not implement, a count or limit is below one, or
            ``num_categories`` disagrees with the categories listed.
        """
        super().__post_init__()
        require_choice(
            "category_selection_mode",
            self.category_selection_mode,
            CATEGORY_SELECTION_MODES,
        )
        require_positive("num_categories", self.num_categories)
        require_positive("total_files", self.total_files)
        field, listed = self._listed_categories()
        require_matching_count(self.num_categories, listed, field)

    def _listed_categories(self):
        """The field listing the categories, and how many it selects.

        ``(None, None)`` when the categories are counted.
        """
        return listed_categories(
            self, IMAGENET1K_SEMANTIC_CATEGORIES, "ImageNet-1K"
        )

    def selected_splits(self) -> List[str]:
        """The splits a download of this configuration reads.

        ``splits`` names them; where it is unset, the keys of
        ``split_ratios`` do, and with neither the default splits are
        read.
        """
        splits = (
            self.splits
            or list(self.split_ratios or ())
            or list(IMAGENET1K_DEFAULT_SPLITS)
        )
        return [splits] if isinstance(splits, str) else list(splits)

    def selected_category_count(self) -> int:
        """How many categories a download of this configuration takes.

        A list of categories is counted; otherwise ``num_categories``,
        or the default count when it is unset.

        Raises
        ------
        ValueError
            If ``num_categories`` is outside 1 to 1000, or a semantic
            group is not one ImageNet-1K defines.
        """
        _, listed = self._listed_categories()
        if listed is not None:
            return listed
        return category_count(
            self.num_categories,
            IMAGENET1K_DEFAULT_CATEGORIES,
            IMAGENET1K_MAX_CATEGORY_ID + 1,
        )

    @classmethod
    def from_simple_spec(
        cls, spec: Union[int, str, List[str], Dict[str, Any]]
    ):
        """Create config from simple specifications."""
        # Convert simple inputs: int -> num_categories, str/list ->
        # splits, dict -> full config
        if isinstance(spec, int):
            return cls(num_categories=spec)
        elif isinstance(spec, str):
            # Interpret as split name (e.g., "train", "validation")
            return cls(splits=spec)
        elif isinstance(spec, list):
            # List of splits (e.g., ["train", "validation"])
            return cls(splits=spec)
        elif isinstance(spec, dict):
            return cls(**spec)
        else:
            raise ValueError(f"Unsupported subset specification: {spec}")

    def to_suffix(self, include_split: bool = True) -> str:
        """The directory-name fragment for this selection.

        Names the splits read, the WordNet node or the semantic groups
        that chose the classes, the number of categories taken, the
        file limit, and streaming when it was asked for. A field left
        unset is named with the value a download uses for it.
        """
        parts = []
        if include_split:
            parts.append(split_entity(self.selected_splits()))
        # The hierarchy query that chose the classes
        if self.parent_category:
            parts.append(f"node-{entity_value(self.parent_category)}")
        if self.semantic_categories:
            parts.append(group_entity(self.semantic_categories))
        parts.append(f"cat-{self.selected_category_count()}")
        if self.files_per_category is not None:
            parts.append(f"fpc-{self.files_per_category}")
        elif self.total_files is not None:
            parts.append(f"files-{self.total_files}")
        if self.streaming:
            parts.append("stream")
        return "_".join(parts)


class ImageNet1KDownloader(BaseDatasetDownloader):
    """
    Downloader for ImageNet1K from Hugging Face.

    Download options:
    - Bulk or streaming downloads
    - Split selection (train/val/test or combinations)
    - Category selection (by count or specific categories)
    - Files per category limits
    - BIDS-inspired output structure
    """

    #: The configuration class this dataset selects by.
    subset_config_class = ImageNet1KSubsetConfig

    #: What ImageNet-1K on Hugging Face calls a stimulus's category.
    category_original_name = "label"

    #: How the items of each class were chosen, set by the read that
    #: chose them and recorded in ``SubsetInfo``. Empty until a
    #: download has read a split.
    _item_selection = None

    honours_item_exclusion = True

    def __init__(
        self,
        subset_spec: Optional[
            Union[str, int, List[str], Dict[str, Any]]
        ] = None,
        config: Optional[DownloadConfig] = None,
        streaming: bool = False,
        **kwargs,
    ):
        """
        Initialize ImageNet1K downloader.

        A configuration without a subset configuration is given the
        default ``ImageNet1KSubsetConfig()``.

        Args:
            subset_spec: Simple specification for subset
            config: Full download configuration
            streaming: Use streaming mode (memory efficient)
            **kwargs: Additional config parameters
        """
        if subset_spec is not None:
            subset_config = ImageNet1KSubsetConfig.from_simple_spec(
                subset_spec
            )
            if config is None:
                config = DownloadConfig(subset_config=subset_config)
            else:
                config.subset_config = subset_config

        if config is None:
            config = DownloadConfig()
        if config.subset_config is None:
            config.subset_config = ImageNet1KSubsetConfig()

        apply_streaming(config, streaming, ImageNet1KSubsetConfig)
        apply_config_options(config, kwargs)

        info = _imagenet1k_info()

        super().__init__(config=config)
        self._info = info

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

    def get_category_names(self) -> List[str]:
        """Get all 1000 ImageNet category names.

        Reads the label names from the streaming handle for the
        Hugging Face ImageNet dataset.

        Returns
        -------
        list of str
            List of 1000 ImageNet category names.

        Raises
        ------
        Exception
            Whatever the hub raises when the dataset cannot be reached.
        """
        from datasets import load_dataset

        # The streaming handle carries the label names without
        # fetching any of the images.
        dataset = load_dataset(
            REPO_ID,
            split="train",
            streaming=True,
            revision=self.source_revision,
            token=self.config.auth_token,
        )
        return dataset.features["label"].names

    def _resolve_splits(
        self, subset_config: ImageNet1KSubsetConfig
    ) -> List[str]:
        """Return the splits to download.

        ``splits`` names them directly. Where it is unset and
        ``split_ratios`` is given, every split the ratios name is
        downloaded. With neither, only ``train`` is downloaded.

        Raises
        ------
        ValueError
            If a ratio names a split that is not being downloaded, or a
            split is not one ImageNet-1K publishes.
        """
        splits = subset_config.splits
        if isinstance(splits, str):
            splits = [splits]
        ratios = subset_config.split_ratios or {}

        if splits is None:
            splits = (
                list(ratios) if ratios else list(IMAGENET1K_DEFAULT_SPLITS)
            )
        else:
            splits = list(splits)
            unrequested = [name for name in ratios if name not in splits]
            if unrequested:
                raise ValueError(
                    f"split_ratios names {unrequested}, which is not among "
                    f"the splits being downloaded ({splits}). Either add it "
                    f"to splits or drop its ratio."
                )

        for split in splits:
            if split not in IMAGENET1K_SPLITS:
                raise ValueError(
                    f"ImageNet-1K split {split!r} not recognised; valid "
                    f"splits are {list(IMAGENET1K_SPLITS)}."
                )
        return splits

    def _resolve_category_selection(
        self, subset_config: ImageNet1KSubsetConfig
    ) -> List[int]:
        """Resolve category selection based on config parameters.

        Processes the subset configuration to determine which ImageNet
        categories to include based on various selection criteria (IDs,
        names, semantic groups, or random/sequential selection).

        Parameters
        ----------
        subset_config : ImageNet1KSubsetConfig
            Configuration object specifying category selection criteria.

        Returns
        -------
        list of int
            List of ImageNet category IDs (0-999) to download.

        Notes
        -----
        Selection priority:
        1. Specific category IDs if provided
        2. Specific category names if provided
        3. Semantic categories if provided
        4. The descendants of a WordNet node, if one is named
        5. Random or sequential selection based on num_categories

        ``exclude_existing_dataset`` holds out the classes of a
        previous set: a counted or WordNet selection is drawn from the
        classes it does not hold, and a listed class it holds raises.

        Raises
        ------
        ValueError
            If a listed class is held by the existing set, or too few
            classes are left outside it for the count.
        """
        listed = self._listed_category_ids(subset_config)
        if listed is not None:
            _refuse_excluded_listed(
                listed,
                self._excluded_class_ids(subset_config),
                subset_config.exclude_existing_dataset,
            )
            return listed

        # Priority 4: a WordNet node names the candidates
        if subset_config.parent_category is not None:
            return self._resolve_parent_category(subset_config)

        return _counted_categories(
            subset_config, self._excluded_class_ids(subset_config)
        )

    def _listed_category_ids(
        self, subset_config: ImageNet1KSubsetConfig
    ) -> Optional[List[int]]:
        """The category IDs a list in the configuration names.

        Read in priority order: IDs, then names or the inherited
        ``categories`` field, then semantic groups. ``None`` when the
        categories are not listed.
        """
        if subset_config.category_ids is not None:
            return category_ids(
                subset_config.category_ids,
                (),
                "ImageNet-1K",
                IMAGENET1K_MAX_CATEGORY_ID,
            )
        for named in (subset_config.category_names, subset_config.categories):
            if named is not None:
                return self._resolve_named_categories(named)
        if subset_config.semantic_categories is not None:
            return self._resolve_semantic_categories(
                subset_config.semantic_categories
            )
        return None

    def _excluded_class_ids(self, subset_config) -> set:
        """The class IDs the existing set named for exclusion holds.

        Empty when no set is named.
        """
        if not subset_config.exclude_existing_dataset:
            return set()
        return set(
            self._get_existing_categories(
                subset_config.exclude_existing_dataset
            )
        )

    def _resolve_named_categories(self, named) -> List[int]:
        """Resolve names, synsets or indices to category IDs.

        Raises
        ------
        ValueError
            If an entry names no ImageNet-1K category.
        """
        selection = resolve_synsets(named)
        # A selection given entirely as synsets resolves without
        # asking the hub what the classes are called.
        names = (
            self.get_category_names()
            if any(isinstance(e, str) for e in selection)
            else ()
        )
        return category_ids(
            selection,
            names,
            "ImageNet-1K",
            IMAGENET1K_MAX_CATEGORY_ID,
        )

    def _resolve_parent_category(
        self, subset_config: "ImageNet1KSubsetConfig"
    ) -> List[int]:
        """Resolve a WordNet node into the classes beneath it.

        ``get_imagenet1k_wordnet_config`` resolves the node itself and
        stores the answer as ``category_ids``. A configuration built
        directly carries the node and nothing else, so the query runs
        here.

        Parameters
        ----------
        subset_config : ImageNet1KSubsetConfig
            The configuration naming the node and its bounds.

        Returns
        -------
        list of int
            The selected category IDs.

        Raises
        ------
        ValueError
            If the node is unknown, ``num_categories`` is outside 1 to
            1000, an excluded category names no node, or the node
            holds fewer classes than were asked for.
        """
        excluded = self._excluded_class_ids(subset_config)

        return self.select_wordnet_categories(
            parent_category=subset_config.parent_category,
            num_classes=category_count(
                subset_config.num_categories,
                IMAGENET1K_DEFAULT_CATEGORIES,
                IMAGENET1K_MAX_CATEGORY_ID + 1,
            ),
            selection_mode=subset_config.category_selection_mode,
            max_depth=subset_config.max_depth,
            exclude_categories=subset_config.exclude_categories,
            exclude_content_types=subset_config.exclude_content_types,
            exclude_class_ids=excluded,
            minimize_overlap=subset_config.minimize_overlap,
            random_seed=subset_config.random_seed,
        )

    def _resolve_semantic_categories(
        self, semantic_categories: List[str]
    ) -> List[int]:
        """Resolve semantic category names to category IDs.

        Converts high-level semantic category names (e.g., 'animals',
        'vehicles') to the corresponding ImageNet class IDs.

        Parameters
        ----------
        semantic_categories : list of str
            List of semantic category names from
            IMAGENET1K_SEMANTIC_CATEGORIES.

        Returns
        -------
        list of int
            Sorted list of unique ImageNet category IDs (0-999).

        Raises
        ------
        ValueError
            If a group is not one of IMAGENET1K_SEMANTIC_CATEGORIES.
        """
        # Aggregate all category IDs from requested semantic groups
        selected = set()
        for semantic_cat in semantic_categories:
            if semantic_cat not in IMAGENET1K_SEMANTIC_CATEGORIES:
                raise ValueError(
                    f"'{semantic_cat}' is not an ImageNet-1K group. The "
                    f"groups are "
                    f"{sorted(IMAGENET1K_SEMANTIC_CATEGORIES)}."
                )
            group = IMAGENET1K_SEMANTIC_CATEGORIES[semantic_cat]
            selected.update(group["categories"])
            self.log(
                f"Added {len(group['categories'])} categories "
                f"from '{semantic_cat}': {group['description']}"
            )

        return sorted(selected)

    def get_available_semantic_categories(self) -> Dict[str, str]:
        """Get available semantic categories and their descriptions.

        Returns
        -------
        dict of {str: str}
            Mapping of semantic category names to their descriptions.

        Examples
        --------
        >>> downloader = ImageNet1KDownloader()
        >>> categories = downloader.get_available_semantic_categories()
        >>> print(categories['animals'])
        'All animal classes including mammals, birds, etc.'
        """
        return {
            name: info["description"]
            for name, info in IMAGENET1K_SEMANTIC_CATEGORIES.items()
        }

    def get_category_details(
        self, category_name: str, include_class_names: bool = True
    ) -> Dict[str, Any]:
        """Get detailed information for a specific semantic category.

        Args:
            category_name: Name of the semantic category
            include_class_names: If True, include actual ImageNet class names

        Returns:
            Dictionary with detailed category information
        """
        if category_name not in IMAGENET1K_SEMANTIC_CATEGORIES:
            available = list(IMAGENET1K_SEMANTIC_CATEGORIES.keys())
            raise ValueError(
                f"Unknown category '{category_name}'. "
                f"Available: {available}"
            )

        cat_info = IMAGENET1K_SEMANTIC_CATEGORIES[category_name]
        details = {
            "name": category_name,
            "description": cat_info["description"],
            "num_classes": len(cat_info["categories"]),
            "category_ids": cat_info["categories"],
        }

        # Add hierarchical information
        hierarchy_info = self._get_category_hierarchy_info(category_name)
        details.update(hierarchy_info)

        # Add class names if requested
        if include_class_names:
            class_names = self.get_category_names()
            details["class_names"] = [
                class_names[cat_id]
                for cat_id in cat_info["categories"]
                if 0 <= cat_id < len(class_names)
            ]

        return details

    def _get_category_hierarchy_info(
        self, category_name: str
    ) -> Dict[str, Any]:
        """Get hierarchy information for a category.

        Parameters
        ----------
        category_name : str
            Name of the semantic category.

        Returns
        -------
        dict
            Dictionary containing:
            - parent_category : str or None
            - child_categories : list of str
            - level : int (hierarchy level, 1 = top)
        """
        hierarchy = _semantic_hierarchy()

        if category_name in hierarchy:
            return {
                "parent_category": hierarchy[category_name]["parent"],
                "child_categories": hierarchy[category_name]["children"],
                "level": self._get_category_level(category_name, hierarchy),
            }
        else:
            return {
                "parent_category": None,
                "child_categories": [],
                "level": 0,
            }

    def _get_category_level(self, category_name: str, hierarchy: Dict) -> int:
        """Get the hierarchy level of a category (1 = top level).

        Parameters
        ----------
        category_name : str
            Name of the category.
        hierarchy : dict
            Hierarchy structure with parent-child relationships.

        Returns
        -------
        int
            Hierarchy level (1 = root, higher numbers = deeper levels).
            Returns 0 if category not found in hierarchy.
        """
        if category_name not in hierarchy:
            return 0

        level = 1
        current = hierarchy[category_name]["parent"]
        while current is not None:
            level += 1
            current = hierarchy[current]["parent"]
        return level

    def _read_hierarchy_rows(self, df, hierarchy):
        """Read the class rows of the hierarchy table."""
        import pandas as pd

        for class_id, row in df.iterrows():
            current_path = []

            # Extract the path from root to leaf
            for level in range(1, 21):  # Up to 20 levels
                cat_col = f"category_level-{level}"
                desc_col = f"description_level-{level}"
                num_col = f"num_classes_level-{level}"

                if (
                    cat_col in row
                    and pd.notna(row[cat_col])
                    and row[cat_col] != ""
                ):
                    category = row[cat_col]
                    description = (
                        row[desc_col] if pd.notna(row[desc_col]) else category
                    )
                    num_classes = row[num_col] if pd.notna(row[num_col]) else 0

                    # Store category info
                    if category not in hierarchy["category_info"]:
                        hierarchy["category_info"][category] = {
                            "description": description,
                            "level": level,
                            "num_classes": num_classes,
                            "children": set(),
                            "paths": [],
                        }

                    # Track categories by level
                    if level not in hierarchy["categories_by_level"]:
                        hierarchy["categories_by_level"][level] = set()
                    hierarchy["categories_by_level"][level].add(category)

                    # Build parent-child relationships
                    if current_path:
                        parent = current_path[-1]
                        if parent not in hierarchy["parent_child_map"]:
                            hierarchy["parent_child_map"][parent] = set()
                        hierarchy["parent_child_map"][parent].add(category)
                        hierarchy["child_parent_map"][category] = parent
                        hierarchy["category_info"][parent]["children"].add(
                            category
                        )

                    current_path.append(category)

            # Store the full path for the leaf category
            if current_path:
                leaf = current_path[-1]
                hierarchy["category_info"][leaf]["paths"].append(
                    current_path.copy()
                )
        return hierarchy

    def _cached_wordnet_hierarchy(self, tsv_path):
        """Return the WordNet hierarchy, loading it when none is held."""
        if (
            not hasattr(self, "_wordnet_hierarchy")
            or self._wordnet_hierarchy is None
        ):
            self._wordnet_hierarchy = self.load_wordnet_hierarchy(tsv_path)
        return self._wordnet_hierarchy

    def load_wordnet_hierarchy(self, tsv_path: str = None) -> Dict[str, Any]:
        """Load ImageNet WordNet hierarchy from TSV file.

        Args:
            tsv_path: Path to the WordNet hierarchy TSV file

        Returns:
            Dictionary containing the parsed hierarchy data
        """
        import pandas as pd

        if tsv_path is None:
            # Derived from WordNet when first needed and kept with
            # the dataset's other cached material. See
            # dnndatasets.vision.wordnet.
            tsv_path = str(
                wordnet.cached_hierarchy_table(self.get_cache_dir())
            )

        if not Path(tsv_path).is_file():
            raise FileNotFoundError(
                f"WordNet hierarchy file not found at {tsv_path}."
            )

        # Load the TSV file
        df = pd.read_csv(tsv_path, sep="\t")

        # Build the hierarchy structure
        hierarchy = {
            "raw_data": df,
            "categories_by_level": {},
            "parent_child_map": {},
            "child_parent_map": {},
            "category_info": {},
            "class_paths": {},  # Map class_id -> list of paths
        }

        # Process each row to extract hierarchy information
        hierarchy = self._read_hierarchy_rows(df, hierarchy)

        # Create class_paths mapping for ImageNet classes
        # Each row corresponds to an ImageNet class ID (0-999)
        hierarchy["class_paths"] = _class_paths_from_rows(df)

        return hierarchy

    def get_class_ids_under_categories(
        self, category_names: List[str], tsv_path: str = None
    ) -> List[int]:
        """Return the ImageNet class IDs under the named categories.

        A class is under a category when its WordNet path passes
        through the category, or when one of the names the dataset
        gives the class is the category's name. Names are compared
        whole, ignoring case and reading underscores as spaces, so
        ``"fox"`` selects ``red fox`` through its path and leaves
        ``ox`` alone, and ``"cat"`` leaves ``catamaran`` alone.

        Args:
            category_names: WordNet category names, or class names as
                the dataset gives them
            tsv_path: Path to WordNet hierarchy TSV file

        Returns:
            Sorted ImageNet class IDs (0-999) under the categories

        Raises:
            ValueError: If a category has no class under it.
        """
        # The class names are the dataset's own, which is what the
        # rest of the class selection reads.
        class_mapping = dict(enumerate(self.get_category_names()))
        class_paths = self._cached_wordnet_hierarchy(tsv_path)["class_paths"]
        _reject_unmatched_categories(
            category_names, class_mapping, class_paths
        )

        named = _class_ids_named(class_mapping, category_names)
        below = _class_ids_below(category_names, class_paths)
        return sorted(set(named) | set(below))

    def _get_existing_categories(self, dataset_dir):
        """Extract category IDs from existing dataset directory structure.

        Scans a previously downloaded ImageNet dataset directory to identify
        which categories are already present.

        Parameters
        ----------
        dataset_dir : str or Path
            Path to existing ImageNet dataset directory.

        Returns
        -------
        set of int
            Set of category IDs (0-999) found in the dataset.

        Raises
        ------
        FileNotFoundError
            If the directory, or its ``stimuli`` directory, does not
            exist.
        ValueError
            If a directory is named like a category directory but does
            not carry a category id.
        """
        existing_cats = set()
        dataset_path = Path(dataset_dir)

        if not dataset_path.exists():
            raise FileNotFoundError(
                f"the dataset to exclude does not exist: {dataset_dir}"
            )

        # Every split the set holds, whatever it is called. Naming
        # train and validation here meant a set built from the test
        # split, or from one under any other name, read as holding no
        # categories, and the exclusion that depended on it quietly
        # excluded nothing.
        stimuli_dir = dataset_path / "stimuli"
        if not stimuli_dir.is_dir():
            raise FileNotFoundError(
                f"the dataset to exclude has no stimuli directory: "
                f"{stimuli_dir}"
            )

        for split_dir in sorted(stimuli_dir.iterdir()):
            if not split_dir.is_dir():
                continue
            existing_cats.update(
                _category_ids_in_split(split_dir, dataset_dir)
            )

        return existing_cats

    def explore_wordnet_category(
        self, category_name: str, max_depth: int = None, tsv_path: str = None
    ) -> Dict[str, Any]:
        """Explore what a WordNet category includes at various levels.

        Args:
            category_name: Name of the category to explore (e.g., 'artifact')
            max_depth: Maximum depth to explore (None = all levels)
            tsv_path: Path to the WordNet hierarchy TSV file

        Returns:
            Dictionary with exploration results
        """
        hierarchy = self._cached_wordnet_hierarchy(tsv_path)

        if category_name not in hierarchy["category_info"]:
            available = list(hierarchy["category_info"].keys())[
                :50
            ]  # Show first 50
            raise ValueError(
                f"Category '{category_name}' not found. "
                f"Available categories include: {available[:10]}... "
                f"(total: {len(hierarchy['category_info'])})"
            )

        category_info = hierarchy["category_info"][category_name]

        result = {
            "category": category_name,
            "description": category_info["description"],
            "level": category_info["level"],
            "num_classes": category_info["num_classes"],
            "ancestry_path": _wordnet_ancestry(hierarchy, category_name),
            "direct_children": _wordnet_direct_children(
                hierarchy, category_name
            ),
            "all_descendants": _wordnet_descendants(
                hierarchy, category_name, max_depth
            ),
            "statistics": {},
        }

        # Calculate statistics
        result["statistics"] = {
            "direct_children_count": len(result["direct_children"]),
            "total_descendants_count": _count_descendants(
                result["all_descendants"]
            ),
            "max_depth_explored": max_depth if max_depth else "all levels",
        }

        return result

    def get_wordnet_categories_at_level(
        self, level: int, tsv_path: str = None
    ) -> List[Dict[str, Any]]:
        """Get all categories at a specific level in the WordNet hierarchy.

        Args:
            level: The hierarchy level (1 = root, higher = deeper)
            tsv_path: Path to WordNet TSV file

        Returns:
            List of category information dictionaries
        """
        hierarchy = self._cached_wordnet_hierarchy(tsv_path)

        if level not in hierarchy["categories_by_level"]:
            available_levels = sorted(hierarchy["categories_by_level"].keys())
            raise ValueError(
                f"Level {level} not found. Available levels: "
                f"{available_levels}"
            )

        categories = []
        for cat_name in hierarchy["categories_by_level"][level]:
            cat_info = hierarchy["category_info"][cat_name]
            categories.append(
                {
                    "name": cat_name,
                    "description": cat_info["description"],
                    "level": cat_info["level"],
                    "num_classes": cat_info["num_classes"],
                    "children_count": len(cat_info["children"]),
                }
            )

        # Sort by number of classes (descending)
        categories.sort(key=lambda x: x["num_classes"], reverse=True)
        return categories

    def find_wordnet_category(
        self, search_term: str, tsv_path: str = None
    ) -> List[Dict[str, Any]]:
        """Find categories containing a search term.

        Args:
            search_term: Term to search for in category names/descriptions
            tsv_path: Path to WordNet TSV file

        Returns:
            List of matching categories
        """
        hierarchy = self._cached_wordnet_hierarchy(tsv_path)

        matches = []
        search_lower = search_term.lower()

        for cat_name, cat_info in hierarchy["category_info"].items():
            if (
                search_lower in cat_name.lower()
                or search_lower in cat_info["description"].lower()
            ):
                matches.append(
                    {
                        "name": cat_name,
                        "description": cat_info["description"],
                        "level": cat_info["level"],
                        "num_classes": cat_info["num_classes"],
                    }
                )

        # Sort by relevance (exact name match first, then by num_classes)
        matches.sort(
            key=lambda x: (
                0 if search_lower == x["name"].lower() else 1,
                -x["num_classes"],
            )
        )

        return matches

    def _wordnet_candidates(
        self,
        hierarchy,
        parent_category,
        max_depth,
        exclude_categories,
    ):
        """Classes under a category, with the path that reached
        them and where the category sits in it.

        A class is a candidate when the category appears in one of
        its paths, that path is within ``max_depth`` of it, and no
        excluded category appears in the same path.
        """
        candidate_classes = []
        for class_id, paths in hierarchy["class_paths"].items():
            for path in paths:
                if parent_category in path:
                    # Check depth constraint
                    parent_idx = path.index(parent_category)
                    if (
                        max_depth is None
                        or (len(path) - parent_idx - 1) <= max_depth
                    ):
                        # Check exclusions
                        excluded = any(
                            exc in path for exc in exclude_categories
                        )
                        if not excluded:
                            candidate_classes.append(
                                (class_id, path, parent_idx)
                            )
                    break
        return candidate_classes

    def _candidates_under_node(
        self, hierarchy, parent_category, max_depth, exclude_categories
    ):
        """Return the candidate classes under a node that exists.

        Raises
        ------
        ValueError
            If the node or an excluded category is not in the
            hierarchy, or no class under it meets the depth and
            exclusion constraints.
        """
        _require_wordnet_node(hierarchy, parent_category)
        _require_known_exclusions(hierarchy, exclude_categories)

        # Get all paths that pass through the parent category
        candidate_classes = self._wordnet_candidates(
            hierarchy,
            parent_category,
            max_depth,
            exclude_categories,
        )

        if not candidate_classes:
            raise ValueError(
                f"No valid classes found under '{parent_category}' "
                f"with given constraints"
            )
        return candidate_classes

    def _choose_wordnet_classes(
        self,
        candidate_classes,
        num_classes,
        selection_mode,
        minimize_overlap,
        random_seed,
    ):
        """Reduce the candidates to the requested number."""
        selected_classes = []
        if selection_mode == "random":
            if minimize_overlap:
                selected_classes = _draw_across_branches(
                    candidate_classes, num_classes, random_seed
                )
            else:
                selected_classes = _draw_at_random(
                    candidate_classes, num_classes, random_seed
                )

        elif selection_mode == "sequential":
            # The lowest class ids under the node, in order. This is
            # what "sequential" means for a selection that names no
            # node, and it is the subset configuration's default, so
            # the two agree.
            selected_classes = sorted(
                class_id for class_id, _, _ in candidate_classes
            )[:num_classes]

        elif selection_mode == "depth_first":
            # Sort by path length (deeper first), then select
            sorted_candidates = sorted(
                candidate_classes, key=lambda x: len(x[1]), reverse=True
            )
            selected_classes = [
                class_id for class_id, _, _ in sorted_candidates[:num_classes]
            ]

        elif selection_mode == "breadth_first":
            # Sort by path length (shallower first), then select
            sorted_candidates = sorted(
                candidate_classes, key=lambda x: len(x[1])
            )
            selected_classes = [
                class_id for class_id, _, _ in sorted_candidates[:num_classes]
            ]

        else:
            raise ValueError(f"Unknown selection_mode: {selection_mode}")
        return selected_classes

    def _without_content_types(
        self,
        selected_classes,
        candidate_classes,
        exclude_content_types,
        tsv_path,
        num_classes,
    ):
        """Drop classes under the excluded categories.

        Dropping them can leave the selection short, so the
        shortfall is made up from candidates that are neither
        already selected nor excluded.
        """
        if exclude_content_types:
            # Get class IDs to exclude based on WordNet hierarchy
            excluded_ids = self.get_class_ids_under_categories(
                exclude_content_types, tsv_path
            )

            # Filter out excluded content
            filtered_classes = [
                cls_id
                for cls_id in selected_classes
                if cls_id not in excluded_ids
            ]

            # If we filtered out too many, try to get more from candidates
            if len(filtered_classes) < num_classes:
                remaining_candidates = [
                    class_id
                    for class_id, _, _ in candidate_classes
                    if class_id not in selected_classes
                    and class_id not in excluded_ids
                ]

                # Add more classes up to the desired number
                additional_needed = num_classes - len(filtered_classes)
                additional_classes = remaining_candidates[:additional_needed]
                filtered_classes.extend(additional_classes)

            selected_classes = filtered_classes
        return selected_classes

    def _usable_candidates(
        self,
        candidate_classes,
        exclude_class_ids,
        num_classes,
        parent_category,
    ):
        """The candidates left once held-out classes are removed.

        Raises if ``num_classes`` is below one, or fewer candidates
        remain than were asked for.
        """
        require_positive("num_classes", num_classes)
        if exclude_class_ids:
            original_count = len(candidate_classes)
            candidate_classes = [
                (class_id, path, parent_idx)
                for class_id, path, parent_idx in candidate_classes
                if class_id not in exclude_class_ids
            ]
            excluded_count = original_count - len(candidate_classes)
            if excluded_count > 0:
                self.log(
                    f"Excluded {excluded_count} existing categories "
                    f"from selection"
                )

        if not candidate_classes:
            raise ValueError(
                "No valid classes found after excluding existing categories. "
                "Try a different parent category or check existing dataset."
            )

        self.log(
            f"Found {len(candidate_classes)} candidate classes for selection"
        )

        if num_classes > len(candidate_classes):
            raise ValueError(
                f"{num_classes} classes were requested under "
                f"'{parent_category}', which has {len(candidate_classes)} "
                f"available with these depth and exclusion settings. "
                f"Request at most {len(candidate_classes)} classes."
            )
        return candidate_classes

    def select_wordnet_categories(
        self,
        parent_category: str,
        num_classes: int = 30,
        selection_mode: str = "random",
        max_depth: Optional[int] = None,
        exclude_categories: Optional[List[str]] = None,
        exclude_content_types: Optional[List[str]] = None,
        exclude_class_ids: Optional[set] = None,
        minimize_overlap: bool = True,
        tsv_path: str = None,
        random_seed: Optional[int] = None,
    ) -> List[int]:
        """Select ImageNet categories based on WordNet hierarchy.

        Args:
            parent_category: WordNet category to select from (e.g., 'artifact')
            num_classes: Number of classes to select
            selection_mode: 'random', 'sequential', 'depth_first', or
                        'breadth_first'
            max_depth: Maximum depth level to consider (None = all levels)
            exclude_categories: List of WordNet categories to exclude
            exclude_content_types: Categories whose classes are removed
                from the selection, matched by whole name
            exclude_class_ids: Class IDs left out of the candidates
            minimize_overlap: If True, avoid selecting from overlapping
                branches
            tsv_path: Path to WordNet hierarchy TSV file
            random_seed: Seed for the 'random' selection mode

        Returns:
            List of ImageNet category IDs (0-999)
        """
        hierarchy = self._cached_wordnet_hierarchy(tsv_path)
        exclude_categories = exclude_categories or []

        candidate_classes = self._candidates_under_node(
            hierarchy, parent_category, max_depth, exclude_categories
        )

        # Apply exclusion of existing dataset categories
        candidate_classes = self._usable_candidates(
            candidate_classes,
            exclude_class_ids,
            num_classes,
            parent_category,
        )

        # Select classes based on mode
        selected_classes = self._choose_wordnet_classes(
            candidate_classes,
            num_classes,
            selection_mode,
            minimize_overlap,
            random_seed,
        )

        # Apply WordNet-based filtering if specified
        selected_classes = self._without_content_types(
            selected_classes,
            candidate_classes,
            exclude_content_types,
            tsv_path,
            num_classes,
        )

        return selected_classes[:num_classes]

    def _existing_class_ids(self, exclude_existing_dataset):
        """Return the class IDs an existing dataset holds, logging them.

        An unset path gives an empty set.
        """
        exclude_class_ids = set()

        if exclude_existing_dataset:
            self.log(f"Checking existing dataset: {exclude_existing_dataset}")
            existing_cats = self._get_existing_categories(
                exclude_existing_dataset
            )
            exclude_class_ids.update(existing_cats)

            if existing_cats:
                self.log(
                    f"Found {len(existing_cats)} existing categories "
                    f"to exclude"
                )
                self.log(
                    f"Existing category IDs: "
                    f"{sorted(list(existing_cats))[:10]}..."
                )
            else:
                self.log("No existing categories found in specified dataset")
        return exclude_class_ids

    def _select_for_query(
        self,
        query,
        num_classes,
        selection_mode,
        exclude_existing_dataset,
        tsv_path,
        random_seed,
    ):
        """Select class IDs under a node, outside an existing dataset.

        ``query`` holds the node and its depth, exclusion and overlap
        settings, under the names ``select_wordnet_categories`` takes.
        """
        exclude_class_ids = self._existing_class_ids(exclude_existing_dataset)

        # Select categories using WordNet hierarchy
        return self.select_wordnet_categories(
            num_classes=num_classes,
            selection_mode=selection_mode,
            exclude_class_ids=exclude_class_ids,
            tsv_path=tsv_path,
            random_seed=random_seed,
            **query,
        )

    def create_wordnet_config(
        self,
        parent_category: str,
        num_classes: int = 30,
        files_per_category: int = 50,
        selection_mode: str = "random",
        max_depth: Optional[int] = None,
        exclude_categories: Optional[List[str]] = None,
        exclude_content_types: Optional[List[str]] = None,
        exclude_existing_dataset: Optional[str] = None,
        minimize_overlap: bool = True,
        splits: Optional[Union[str, List[str]]] = None,
        split_ratios: Optional[Dict[str, float]] = None,
        streaming: bool = True,
        tsv_path: str = None,
        random_seed: Optional[int] = None,
    ) -> "DownloadConfig":
        """Create a download configuration using WordNet hierarchy.

        Args:
            parent_category: WordNet category to select from
            num_classes: Number of classes to select
            files_per_category: Number of files per selected class
            selection_mode: How to select classes ('random',
                'sequential', 'depth_first' or 'breadth_first')
            max_depth: Maximum depth from parent category
            exclude_categories: Categories to exclude from selection
            exclude_content_types: Categories whose classes are
                removed from the selection, matched by whole name
            exclude_existing_dataset: Dataset whose categories are left out
            minimize_overlap: Minimize overlap between selected branches
            splits: Which data splits to include
            split_ratios: Share of ``files_per_category`` each split
                takes; with ``splits`` unset, the ratios name the splits
            streaming: Use streaming mode for download
            tsv_path: Path to WordNet hierarchy TSV file
            random_seed: Seed for the 'random' selection of classes and,
                in bulk mode, the draw of items within each class

        Returns:
            Configured DownloadConfig object
        """
        # The node query, passed to the selection and recorded in the
        # subset configuration under the same names.
        query = dict(
            parent_category=parent_category,
            max_depth=max_depth,
            exclude_categories=exclude_categories,
            exclude_content_types=exclude_content_types,
            minimize_overlap=minimize_overlap,
        )

        selected_ids = self._select_for_query(
            query,
            num_classes,
            selection_mode,
            exclude_existing_dataset,
            tsv_path,
            random_seed,
        )
        return DownloadConfig(
            subset_config=_wordnet_subset_config(
                selected_ids,
                query,
                num_classes,
                files_per_category,
                selection_mode,
                random_seed,
                splits,
                split_ratios,
                streaming,
                exclude_existing_dataset,
            )
        )

    def _every_category_complete(self, split, plan, category_counts):
        """Whether every selected category has reached its limit."""
        target_per_cat = plan.split_file_limits.get(
            split, plan.files_per_category
        )
        complete = _complete_categories(
            plan.selected_categories, category_counts, target_per_cat
        )
        return len(complete) == len(plan.selected_categories)

    def _report_progress(
        self, idx, split, plan, category_counts, total_downloaded
    ):
        """Report what has been read so far, and whether to stop.

        Every hundredth sample reports the running count; every five
        hundredth also reports how many categories are finished and
        names up to five that are behind. Returns True when every
        selected category has reached its limit.
        """
        self.log(
            f"  Downloaded {total_downloaded} images "
            f"({len(category_counts)} categories)"
        )

        if not (
            plan.files_per_category
            and plan.selected_categories
            and (idx + 1) % 500 == 0
        ):
            return False

        target_per_cat = plan.split_file_limits.get(
            split, plan.files_per_category
        )
        complete_count = len(
            _complete_categories(
                plan.selected_categories, category_counts, target_per_cat
            )
        )
        self.log(
            f"    Progress: {complete_count}/"
            f"{len(plan.selected_categories)} categories complete"
        )

        behind = [
            f"class_{cat:04d}:"
            f"{category_counts.get(cat, 0)}/{target_per_cat}"
            for cat in plan.selected_categories[:5]
            if category_counts.get(cat, 0) < target_per_cat
        ]
        if behind:
            self.log(f"    Behind: {', '.join(behind)}")

        if complete_count == len(plan.selected_categories):
            self.log(
                f"  ✓ All {len(plan.selected_categories)} categories "
                f"complete for {split}"
            )
            return True
        return False

    def _write_sample(self, sample, label, idx, split, plan):
        """Write one image, and return the events row describing it.

        Returns None when the row could not be written as a JPEG, which
        the caller counts as skipped. The row's ``stim_file`` is the
        path a reader of the events file follows to find the image, so
        it has to agree with where the image was just written.
        """
        from ..utils import write_jpeg

        category_dir = plan.stimuli_dir / split / f"class_{label:04d}"
        category_dir.mkdir(parents=True, exist_ok=True)

        image_name = f"{idx:07d}.jpg"
        if not write_jpeg(sample["image"], category_dir / image_name):
            return None

        return {
            "identifier": idx,
            "source_ref": f"{split}:{idx}",
            "image": image_name,
            "database": "ImageNet1K",
            "stim_file": (f"stimuli/{split}/class_{label:04d}/{image_name}"),
            "split": split,
            "identity_folder": f"class_{label:04d}",
            "label": label,
            "synset_id": plan.synset_ids[label],
            "category": plan.class_names[label],
        }

    def _read_samples(
        self,
        split,
        plan,
        dataset,
        category_counts,
        split_limit,
        total_downloaded,
        events_data,
        drawn=None,
        excluded=frozenset(),
    ):
        """Read the split's samples, writing the ones it keeps.

        ``excluded`` names positions to leave out, which applies in
        either retrieval mode: the loop enumerates the positions, so
        skipping named ones needs no lookahead. Only the seeded draw
        needs the labels up front, and that is what ``drawn`` is.

        ``drawn`` names the positions to keep where they were settled
        before reading began, which a materialised split allows and a
        stream does not. Without it a category is filled by counting
        entries as they are read.

        Returns when every selected category has reached its
        limit, or when the stream ends. ``events_data`` is
        appended to; the two numbers returned are the running
        total with this split's images added, and how many images
        could not be written.
        """
        skipped = 0
        last_progress_time = time.time()
        for idx, sample in enumerate(dataset):
            last_progress_time = self._log_throughput(
                idx + 1, last_progress_time
            )

            if self._stream_satisfied(plan, category_counts, split_limit):
                return total_downloaded, skipped

            if plan.total_files and total_downloaded >= plan.total_files:
                return total_downloaded, skipped

            label = sample["label"]
            if _passes_over(
                idx,
                label,
                plan,
                category_counts,
                split_limit,
                drawn,
                excluded,
            ):
                continue

            # Save image with error handling
            row = self._write_sample(sample, label, idx, split, plan)
            if row is None:
                skipped += 1
                continue

            category_counts[label] = category_counts.get(label, 0) + 1
            total_downloaded += 1
            # Reset the progress timer on success.
            last_progress_time = time.time()
            events_data.append(row)

            if self._split_finished(
                idx, split, plan, category_counts, total_downloaded
            ):
                return total_downloaded, skipped
        return total_downloaded, skipped

    def _log_throughput(self, samples_processed, last_progress_time):
        """Log the read rate every hundredth sample.

        A clock that has not advanced since ``last_progress_time``
        logs a rate of 0. Returns the time the next rate is measured
        from.
        """
        if samples_processed % 100 != 0:
            return last_progress_time
        current_time = time.time()
        elapsed = current_time - last_progress_time
        rate = samples_processed / elapsed if elapsed > 0 else 0
        self.log(
            f"    Processed {samples_processed} samples "
            f"({rate:.1f} samples/sec)"
        )
        return current_time

    def _stream_satisfied(self, plan, category_counts, split_limit):
        """Whether a stream has every selected category at its limit.

        Logs when it has. A materialised split, or a read with no
        selection or no limit, is never satisfied here.
        """
        if not (plan.streaming and plan.selected_categories and split_limit):
            return False
        # Check if we have sufficient data across all categories
        sufficient_cats = _complete_categories(
            plan.selected_categories, category_counts, split_limit
        )

        # Stop when ALL categories have the requested number of images
        total_categories = len(plan.selected_categories)
        if len(sufficient_cats) == total_categories:
            self.log(f"  ✅ All {total_categories} categories complete!")
            return True
        return False

    def _split_finished(
        self, idx, split, plan, category_counts, total_downloaded
    ):
        """Whether reading can stop after the sample at ``idx``.

        Every hundredth position reports progress, every fiftieth
        checks that each selected category has reached its limit.
        """
        if (idx + 1) % 100 == 0:
            if self._report_progress(
                idx, split, plan, category_counts, total_downloaded
            ):
                return True

        # Also check completion every 50 images (more frequent)
        if (
            (idx + 1) % 50 == 0
            and plan.files_per_category
            and plan.selected_categories
        ):
            if self._every_category_complete(split, plan, category_counts):
                self.log(
                    f"  ✓ Early completion: All "
                    f"{len(plan.selected_categories)} categories done!"
                )
                return True
        return False

    def _download_split(
        self,
        split,
        plan,
        total_downloaded,
        events_data,
    ):
        """Read one split, writing its images and its events rows.

        ``events_data`` is appended to. ``total_downloaded`` comes
        in as the running total across splits, because the
        ``total_files`` cap counts every split together, and comes
        back with this split's images added. The second value
        returned is how many images this split could not write.
        """
        skipped = 0
        self.log(f"\nProcessing split: {split}")

        # Track files per category for this split
        category_counts = {}
        split_limit = (
            plan.split_file_limits.get(split)
            if plan.split_file_limits
            else None
        )

        if split_limit and plan.selected_categories:
            expected_total = len(plan.selected_categories) * split_limit
            self.log(f"  Target: {split_limit} images per category")
            self.log(
                f"  Expected total: {expected_total} images for this split"
            )

        dataset = self._load_split(split, plan)
        self._log_stream_settings(plan)

        total_downloaded, skipped = self._read_samples(
            split,
            plan,
            dataset,
            category_counts,
            split_limit,
            total_downloaded,
            events_data,
            excluded=excluded_positions(self.excluded_item_refs, split),
            drawn=self._drawn_positions(dataset, plan, split_limit, split),
        )
        return total_downloaded, skipped

    def _load_split(self, split, plan):
        """Open a split as a stream, or materialise it in the cache."""
        from datasets import load_dataset

        # Load dataset with optimized streaming
        if plan.streaming:
            # For streaming mode, load without cache to avoid bulk download
            return load_dataset(
                REPO_ID,
                split=split,
                streaming=True,
                revision=self.source_revision,
                token=self.config.auth_token,
                # Don't use cache_dir in streaming to avoid bulk download
            )
        return load_dataset(
            REPO_ID,
            split=split,
            streaming=False,
            cache_dir=str(plan.cache_dir),
            revision=self.source_revision,
            token=self.config.auth_token,
        )

    def _log_stream_settings(self, plan):
        """Log how a stream over selected categories is read."""
        if plan.streaming and plan.selected_categories:
            self.log(
                f"  Processing stream for {len(plan.selected_categories)} "
                f"target categories"
            )
            self.log("  Streaming mode: downloading only as needed")
            self.log("  Progress updates every 100 samples")

    def _drawn_positions(self, dataset, plan, split_limit, split):
        """The positions to keep, where the seed can settle them.

        A materialised split answers for its label column at once, so
        each selected class's membership is known before anything is
        written and the items are drawn under the seed. A stream is
        read in the source's order.
        """
        if plan.streaming or not plan.selected_categories:
            self._item_selection = "source-order"
            return None
        if not split_limit:
            self._item_selection = "source-order"
            return None
        self._item_selection = "seeded"
        return positions_to_read(
            dataset["label"],
            plan.selected_categories,
            split_limit,
            plan.random_seed,
            exclude=excluded_positions(self.excluded_item_refs, split),
        )

    def _load_class_names_and_synsets(self):
        """The 1,000 class names, and their synsets.

        Both are indexed by the label a dataset row carries.
        """
        from datasets import load_dataset

        self.log("\nLoading ImageNet class names and synset IDs...")

        temp_dataset = load_dataset(
            REPO_ID,
            split="train",
            streaming=True,
            revision=self.source_revision,
            token=self.config.auth_token,
        )
        raw_class_names = temp_dataset.features["label"].names
        self.log(f"Loaded {len(raw_class_names)} class names from ImageNet-1K")

        # The class names come from the data; the synsets they
        # correspond to are recorded alongside the package, since the
        # dataset does not carry them.
        class_names = list(raw_class_names)
        synset_ids = list(IMAGENET1K_SYNSETS)

        self.log(f"  Example: {synset_ids[0]} -> {class_names[0]}")
        return class_names, synset_ids

    def _write_description(
        self, dataset_dir, subset_config, selected_categories
    ):
        """Record what this dataset is and how it was selected."""
        from ..bids import (
            create_dataset_description,
            write_dataset_description,
        )

        desc = create_dataset_description(
            name=self.info.name,
            description=self.info.description,
            authors=list(IMAGENET1K_AUTHORS),
            license=self.info.stated_license,
            homepage=self.info.homepage,
            citation=self.info.citation,
            version=self.info.version,
            subset_info=subset_info(
                subset_config,
                resolved_categories=selected_categories,
                source_splits=self.source_splits,
                item_selection=self._item_selection,
                excluded_items=(len(self.excluded_item_refs) or None),
            ),
            generated_by=generated_by(subset_config),
            **source_version(REPO_ID, self.source_revision),
        )
        write_dataset_description(dataset_dir, desc)

        # A node selected these categories, so the table they were
        # selected by belongs with the data, under its own licence. The
        # recorded specification decides, not this instance: the helper
        # resolves the node elsewhere and hands back category_ids.
        if wordnet.selected_by_node(subset_config):
            wordnet.write_wordnet_sourcedata(
                dataset_dir,
                wordnet.cached_hierarchy_table(self.get_cache_dir()),
            )

    def _write_events_files(self, dataset_dir, splits, events_data):
        """One events file per split, sorted by class."""
        from ..bids import create_events_files

        for split in splits:
            split_events = [e for e in events_data if e["split"] == split]
            if split_events:
                # Sort events by class (identity_folder) and then by identifier
                split_events.sort(
                    key=lambda x: (x["identity_folder"], x["identifier"])
                )
                create_events_files(
                    dataset_dir=dataset_dir,
                    split=split,
                    events_data=split_events,
                    metadata=_EVENTS_COLUMN_METADATA,
                    category_original_name=self.category_original_name,
                )

    def _cache_directory(self, config, dataset_dir):
        """Where the hub may cache what it downloads.

        ``HF_DATASETS_CACHE`` wins when it is set, which is how a test
        keeps the hub out of a developer's own cache.
        """
        import os

        from_environment = os.environ.get("HF_DATASETS_CACHE")
        cache_dir = Path(
            from_environment or config.cache_dir or (dataset_dir / "_cache")
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir

    def _plan_download(self, subset_config, splits, cache_dir, stimuli_dir):
        """Work out what the request asks of every split."""
        streaming = bool(subset_config.streaming)

        self.log(f"Loading ImageNet1K from Hugging Face (splits: {splits})...")
        self.log(f"Mode: {'Streaming' if streaming else 'Bulk download'}")

        selected_categories = self._resolve_category_selection(subset_config)

        # Load class names and synset IDs from dataset metadata once and
        # reuse for all splits. Streaming mode avoids downloading data.
        class_names, synset_ids = self._load_class_names_and_synsets()

        return _SplitPlan(
            selected_categories=selected_categories,
            files_per_category=subset_config.files_per_category,
            split_file_limits=split_file_limits(subset_config, splits),
            random_seed=subset_config.random_seed,
            total_files=subset_config.total_files,
            streaming=streaming,
            cache_dir=cache_dir,
            stimuli_dir=stimuli_dir,
            class_names=class_names,
            synset_ids=synset_ids,
        )

    def download(
        self, output_dir: str = None, config: "DownloadConfig" = None, **kwargs
    ):
        """Download ImageNet1K dataset from Hugging Face.

        A configuration without a subset configuration is given the
        default ``ImageNet1KSubsetConfig()`` (30 categories in label
        order from the train split, read in the retrieval mode the
        source declares first) before the dataset directory is named,
        so the directory and the record describe what was downloaded.

        Warnings PIL raises about corrupt EXIF data are not shown
        while the download runs; the caller's warning filters are
        restored when it returns.

        Raises
        ------
        ValueError
            If no configuration is given and the downloader holds none.
        """
        # Use provided config or fallback to instance config
        config = config or self.config
        if config is None:
            raise ValueError("No configuration provided")
        if config.subset_config is None:
            config.subset_config = ImageNet1KSubsetConfig()
            self.resolve_retrieval_mode()

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=UserWarning,
                message=".*Corrupt EXIF data.*",
            )
            return self._download_with(config, output_dir, kwargs)

    def _download_with(self, config, output_dir, kwargs):
        """Download the subset ``config`` describes.

        ``output_dir`` replaces the configured dataset directory, and
        ``kwargs`` may carry ``force_download``.
        """
        from ..bids import create_bids_structure
        from ..utils import warn_about_skipped

        subset_config = config.subset_config

        # Use provided output_dir or fallback to config data_dir
        dataset_dir = Path(output_dir or self.get_dataset_dir())

        # Check if dataset already exists (only if not using explicit
        # output_dir)
        if not output_dir and self._keeps_existing(dataset_dir, kwargs):
            return {"dataset_dir": str(dataset_dir)}

        cache_dir = self._cache_directory(config, dataset_dir)

        structure = create_bids_structure(dataset_dir, create_stimuli_dir=True)
        splits = self._resolve_splits(subset_config)
        plan = self._plan_download(
            subset_config, splits, cache_dir, structure["stimuli"]
        )

        events_data, total_downloaded, skipped = self._download_splits(
            splits, plan
        )

        # Create BIDS metadata, then events files for each split
        self._write_description(
            dataset_dir, subset_config, plan.selected_categories
        )
        self._write_events_files(dataset_dir, splits, events_data)

        warn_about_skipped(skipped, total_downloaded + skipped)

        self.log(f"\nDownload complete. Dataset stored at: {dataset_dir}")
        self.log(f"Total images: {total_downloaded}")
        return _download_result(
            dataset_dir, total_downloaded, skipped, plan, splits
        )

    def _keeps_existing(self, dataset_dir, kwargs):
        """Whether an existing dataset stays, logging that it does.

        ``force_download`` in ``kwargs`` is passed to
        ``check_existing_dataset``.
        """
        if not self.check_existing_dataset(kwargs.get("force_download", None)):
            self.log(
                f"Skipping download. Dataset exists at: " f"{dataset_dir}"
            )
            return True
        return False

    def _download_splits(self, splits, plan):
        """Read every split in turn.

        Returns the events rows, the images written, and how many
        images could not be written, across all splits.
        """
        events_data = []
        total_downloaded = 0
        # Images a hub row could not yield as a JPEG. Counted and
        # reported together.
        skipped = 0

        for split in splits:
            total_downloaded, split_skipped = self._download_split(
                split, plan, total_downloaded, events_data
            )
            skipped += split_skipped
        return events_data, total_downloaded, skipped


def _counted_defaults(num_categories, files_per_category):
    """The count and file limit of a selection that lists no categories.

    Each value given is kept; an unset one takes the default.
    """
    if num_categories is None:
        num_categories = IMAGENET1K_DEFAULT_CATEGORIES
    if files_per_category is None:
        files_per_category = IMAGENET1K_DEFAULT_FILES_PER_CATEGORY
    return num_categories, files_per_category


def get_imagenet1k_config(
    data_dir: Union[str, Path] = "./dnndatasets",
    num_categories: Optional[int] = None,
    files_per_category: Optional[int] = None,
    splits: Union[str, List[str]] = ["train", "validation"],
    split_ratios: Optional[Dict[str, float]] = None,
    streaming: bool = True,
    category_selection_mode: str = "sequential",
    category_ids: Optional[List[int]] = None,
    category_names: Optional[List[str]] = None,
    categories: Optional[List[Union[int, str]]] = None,
    semantic_categories: Optional[List[str]] = None,
    random_seed: Optional[int] = None,
) -> DownloadConfig:
    """Create configuration for ImageNet1K download.

    Parameters
    ----------
    data_dir : str or Path, default="./dnndatasets"
        Where the set is written.
    num_categories, files_per_category : int, optional
        Number of categories, and files per category. Without listed
        categories, 30 and 72 when not given; with them, no count and
        every file unless given.
    splits, split_ratios : list of str, dict, optional
        Splits to download, and their shares, e.g. {"train": 0.8}.
    streaming, category_selection_mode : bool, str
        Whether to stream (default True); "sequential" (default) or
        "random" category selection.
    category_ids, category_names, categories : list, optional
        Category IDs (0-999); names; or synsets, names and IDs mixed.
    semantic_categories : list of str, optional
        Semantic groups, e.g. ['animals', 'plants'].
    random_seed : int, optional
        Seed for the "random" category selection mode.

    Returns
    -------
    DownloadConfig
        Carries the selection as its ``subset_config``.

    Raises
    ------
    ValueError
        If a count or limit is below one, or disagrees with the list.
    """
    listed = (category_ids, category_names, categories, semantic_categories)
    if all(selection is None for selection in listed):
        num_categories, files_per_category = _counted_defaults(
            num_categories, files_per_category
        )
    subset_config = ImageNet1KSubsetConfig(
        num_categories=num_categories,
        files_per_category=files_per_category,
        splits=splits,
        split_ratios=split_ratios,
        streaming=streaming,
        category_selection_mode=category_selection_mode,
        category_ids=category_ids,
        category_names=category_names,
        categories=categories,
        semantic_categories=semantic_categories,
        random_seed=random_seed,
    )
    return DownloadConfig(data_dir=data_dir, subset_config=subset_config)


def get_imagenet1k_wordnet_config(
    parent_category: str,
    num_classes: int = 30,
    files_per_category: int = 50,
    selection_mode: str = "random",
    max_depth: Optional[int] = None,
    exclude_categories: Optional[List[str]] = None,
    exclude_content_types: Optional[List[str]] = None,
    exclude_existing_dataset: Optional[str] = None,
    minimize_overlap: bool = True,
    splits: Optional[Union[str, List[str]]] = None,
    split_ratios: Optional[Dict[str, float]] = None,
    streaming: bool = True,
    tsv_path: str = None,
    random_seed: Optional[int] = None,
) -> "DownloadConfig":
    """Create ImageNet1K configuration using WordNet hierarchy selection.

    Parameters
    ----------
    parent_category : str
        WordNet category to select from (e.g., 'artifact', 'living_thing').
    num_classes : int, default=30
        Number of ImageNet classes to select.
    files_per_category : int, default=50
        Number of files to download per selected class.
    selection_mode : str, default="random"
        'random', 'sequential', 'depth_first' or 'breadth_first'.
    max_depth : int or None, default=None
        Maximum depth from parent category (None = no limit).
    exclude_categories : list or None, default=None
        WordNet categories whose classes are not candidates.
    exclude_content_types : list or None, default=None
        Categories whose classes are left out, matched by whole name.
    exclude_existing_dataset : str or None, default=None
        Existing dataset whose categories are excluded (held-out analysis).
    minimize_overlap : bool, default=True
        If True, avoid selecting classes from overlapping hierarchy branches.
    splits : str or list, default=None
        Data splits to download ('train', 'validation', 'test').
    split_ratios : dict or None, default=None
        Share of ``files_per_category`` per split; names unset splits.
    streaming : bool, default=True
        Use streaming mode for memory-efficient downloads.
    tsv_path : str or None, default=None
        Path to WordNet hierarchy TSV file.
    random_seed : int or None, default=None
        Seed for the 'random' class selection and the bulk item draw.

    Returns
    -------
    DownloadConfig
        The selected class IDs, with the query that chose them.
    """
    return ImageNet1KDownloader().create_wordnet_config(
        parent_category=parent_category,
        num_classes=num_classes,
        files_per_category=files_per_category,
        selection_mode=selection_mode,
        max_depth=max_depth,
        exclude_categories=exclude_categories,
        exclude_content_types=exclude_content_types,
        random_seed=random_seed,
        exclude_existing_dataset=exclude_existing_dataset,
        minimize_overlap=minimize_overlap,
        splits=splits,
        split_ratios=split_ratios,
        streaming=streaming,
        tsv_path=tsv_path,
    )
