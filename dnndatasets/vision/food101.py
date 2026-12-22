"""
Food-101 dataset downloader with support for Hugging Face datasets.

This module downloads and organizes Food-101 datasets from Hugging Face,
with options for:
- Bulk or streaming downloads
- Split selection (train, test, or combinations)
- Category/class selection with exclusions
- Files per category limits
"""

import copy
import time
import random
import warnings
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

from .categories import category_ids
from ..provenance import generated_by, subset_info
from ..quotas import split_file_limits
from ..exclusion import excluded_positions
from ..naming import group_entity, split_entity
from ..selection import positions_to_read
from ..sources import source_version
from ..utils import warn_about_skipped

# The splits Food-101 publishes.
# The splits a caller may ask for, under the names the Food-101
# publication uses. The Hugging Face mirror calls the held-out half
# "validation"; _download_split maps onto that, so the mirror's
# spelling stays an implementation detail.
FOOD101_SPLITS = ("train", "test")

# Food-101 numbers its categories 0-100.
FOOD101_MAX_CATEGORY_ID = 100

#: The number of categories selected when a configuration counts
#: them and gives no count.
FOOD101_DEFAULT_CATEGORIES = 10

#: The authors of the paper the dataset asks to be cited, Bossard et
#: al., ECCV 2014, in its order.
FOOD101_AUTHORS = ("Lukas Bossard", "Matthieu Guillaumin", "Luc Van Gool")


#: The Hugging Face dataset repository the images come from.
REPO_ID = "ethz/food101"

#: How categories can be chosen: by position or by seeded draw.
CATEGORY_SELECTION_MODES = ("sequential", "random")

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
        "Description": "Image filename within the category folder",
        "LongName": "Image Filename",
    },
    "database": {
        "Description": "Name of the source database (Food-101)",
        "LongName": "Source Database",
    },
    "stim_file": {
        "Description": (
            "Relative path to the stimulus image file from dataset root"
        ),
        "LongName": "Stimulus File Path",
    },
    "split": {
        "Description": "Dataset split (train/test)",
        "LongName": "Dataset Split",
    },
    "identity_folder": {
        "Description": "Category folder name in format NNN_name",
        "LongName": "Category Folder",
    },
    "label": {
        "Description": (
            "Numeric class label (0-100) corresponding to the "
            "Food-101 category"
        ),
        "LongName": "Class Label",
    },
    "category": {
        "Description": "Category name with underscores replaced",
        "LongName": "Category",
    },
}


# Groups of Food-101 classes, for selecting a subset by kind. A class
# may belong to several groups, and a class belongs to no group where
# none of them describes it.
FOOD101_SEMANTIC_CATEGORIES = {
    "vegetables": {
        "description": "Dishes built on a vegetable or legume",
        "categories": [
            "beet_salad",
            "caprese_salad",
            "edamame",
            "falafel",
            "french_fries",
            "greek_salad",
            "guacamole",
            "hummus",
            "onion_rings",
            "seaweed_salad",
        ],
    },
    "meat": {
        "description": "Red meat and pork dishes",
        "categories": [
            "baby_back_ribs",
            "beef_carpaccio",
            "beef_tartare",
            "filet_mignon",
            "pork_chop",
            "prime_rib",
            "steak",
        ],
    },
    "poultry": {
        "description": "Chicken and duck dishes",
        "categories": [
            "chicken_curry",
            "chicken_quesadilla",
            "chicken_wings",
            "foie_gras",
            "peking_duck",
        ],
    },
    "seafood": {
        "description": "Fish and shellfish dishes",
        "categories": [
            "ceviche",
            "clam_chowder",
            "crab_cakes",
            "fish_and_chips",
            "fried_calamari",
            "grilled_salmon",
            "lobster_bisque",
            "lobster_roll_sandwich",
            "mussels",
            "oysters",
            "sashimi",
            "scallops",
            "shrimp_and_grits",
            "sushi",
            "takoyaki",
            "tuna_tartare",
        ],
    },
    "fried": {
        "description": "Deep-fried and pan-fried preparations",
        "categories": [
            "beignets",
            "churros",
            "donuts",
            "falafel",
            "fish_and_chips",
            "french_fries",
            "fried_calamari",
            "fried_rice",
            "onion_rings",
        ],
    },
    "grilled": {
        "description": "Grilled and barbecued dishes",
        "categories": [
            "baby_back_ribs",
            "filet_mignon",
            "grilled_cheese_sandwich",
            "grilled_salmon",
            "hamburger",
            "hot_dog",
            "pork_chop",
            "steak",
        ],
    },
    "breakfast": {
        "description": "Breakfast and brunch dishes",
        "categories": [
            "breakfast_burrito",
            "croque_madame",
            "eggs_benedict",
            "french_toast",
            "huevos_rancheros",
            "omelette",
            "pancakes",
            "waffles",
        ],
    },
    "desserts": {
        "description": "Sweet dishes, pastries and frozen desserts",
        "categories": [
            "apple_pie",
            "baklava",
            "beignets",
            "bread_pudding",
            "cannoli",
            "carrot_cake",
            "cheesecake",
            "chocolate_cake",
            "chocolate_mousse",
            "churros",
            "creme_brulee",
            "cup_cakes",
            "donuts",
            "frozen_yogurt",
            "ice_cream",
            "macarons",
            "panna_cotta",
            "red_velvet_cake",
            "strawberry_shortcake",
            "tiramisu",
        ],
    },
    "italian": {
        "description": "Italian dishes",
        "categories": [
            "bruschetta",
            "cannoli",
            "caprese_salad",
            "garlic_bread",
            "gnocchi",
            "lasagna",
            "panna_cotta",
            "pizza",
            "ravioli",
            "risotto",
            "spaghetti_bolognese",
            "spaghetti_carbonara",
            "tiramisu",
        ],
    },
    "asian": {
        "description": "East and Southeast Asian dishes",
        "categories": [
            "bibimbap",
            "dumplings",
            "edamame",
            "fried_rice",
            "gyoza",
            "hot_and_sour_soup",
            "miso_soup",
            "pad_thai",
            "peking_duck",
            "pho",
            "ramen",
            "sashimi",
            "seaweed_salad",
            "spring_rolls",
            "sushi",
            "takoyaki",
        ],
    },
    "mexican": {
        "description": "Mexican dishes",
        "categories": [
            "breakfast_burrito",
            "chicken_quesadilla",
            "guacamole",
            "huevos_rancheros",
            "nachos",
            "tacos",
        ],
    },
    "indian": {
        "description": "Indian dishes",
        "categories": [
            "chicken_curry",
            "samosa",
        ],
    },
    "soups": {
        "description": "Soups and broths",
        "categories": [
            "clam_chowder",
            "french_onion_soup",
            "hot_and_sour_soup",
            "lobster_bisque",
            "miso_soup",
            "pho",
            "ramen",
        ],
    },
    "salads": {
        "description": "Salads",
        "categories": [
            "beet_salad",
            "caesar_salad",
            "caprese_salad",
            "greek_salad",
            "seaweed_salad",
        ],
    },
    "sandwiches": {
        "description": "Sandwiches and filled breads",
        "categories": [
            "club_sandwich",
            "croque_madame",
            "grilled_cheese_sandwich",
            "hamburger",
            "hot_dog",
            "lobster_roll_sandwich",
            "pulled_pork_sandwich",
        ],
    },
}


# The 101 published Food-101 category names, in the order the
# dataset gives them. Read when the dataset's own label names
# cannot be reached.
_FALLBACK_CATEGORY_NAMES = [
    "apple_pie",
    "baby_back_ribs",
    "baklava",
    "beef_carpaccio",
    "beef_tartare",
    "beet_salad",
    "beignets",
    "bibimbap",
    "bread_pudding",
    "breakfast_burrito",
    "bruschetta",
    "caesar_salad",
    "cannoli",
    "caprese_salad",
    "carrot_cake",
    "ceviche",
    "cheesecake",
    "cheese_plate",
    "chicken_curry",
    "chicken_quesadilla",
    "chicken_wings",
    "chocolate_cake",
    "chocolate_mousse",
    "churros",
    "clam_chowder",
    "club_sandwich",
    "crab_cakes",
    "creme_brulee",
    "croque_madame",
    "cup_cakes",
    "deviled_eggs",
    "donuts",
    "dumplings",
    "edamame",
    "eggs_benedict",
    "escargots",
    "falafel",
    "filet_mignon",
    "fish_and_chips",
    "foie_gras",
    "french_fries",
    "french_onion_soup",
    "french_toast",
    "fried_calamari",
    "fried_rice",
    "frozen_yogurt",
    "garlic_bread",
    "gnocchi",
    "greek_salad",
    "grilled_cheese_sandwich",
    "grilled_salmon",
    "guacamole",
    "gyoza",
    "hamburger",
    "hot_and_sour_soup",
    "hot_dog",
    "huevos_rancheros",
    "hummus",
    "ice_cream",
    "lasagna",
    "lobster_bisque",
    "lobster_roll_sandwich",
    "macaroni_and_cheese",
    "macarons",
    "miso_soup",
    "mussels",
    "nachos",
    "omelette",
    "onion_rings",
    "oysters",
    "pad_thai",
    "paella",
    "pancakes",
    "panna_cotta",
    "peking_duck",
    "pho",
    "pizza",
    "pork_chop",
    "poutine",
    "prime_rib",
    "pulled_pork_sandwich",
    "ramen",
    "ravioli",
    "red_velvet_cake",
    "risotto",
    "samosa",
    "sashimi",
    "scallops",
    "seaweed_salad",
    "shrimp_and_grits",
    "spaghetti_bolognese",
    "spaghetti_carbonara",
    "spring_rolls",
    "steak",
    "strawberry_shortcake",
    "sushi",
    "tacos",
    "takoyaki",
    "tiramisu",
    "tuna_tartare",
    "waffles",
]


# How a requested split maps onto the ones Food-101 publishes. It has
# train and validation; "test" is the held-out half, which is the same
# data as validation.
_SPLIT_MAPPING = {
    "train": "train",
    "validation": "validation",
    "test": "validation",
}


def _save_pil_image(image, category_dir, filename, stacklevel):
    """Save a PIL image as ``category_dir / filename``, a JPEG.

    Creates ``category_dir`` first. Anything other than a PIL image is
    not saved; a warning naming the file is attributed ``stacklevel``
    frames up. Returns whether the image was saved.
    """
    from PIL import Image

    # Create directory structure
    category_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(image, Image.Image):
        image.save(category_dir / filename, "JPEG", quality=95)
        return True
    warnings.warn(
        f"unexpected image format for {filename}, " f"so it was skipped",
        stacklevel=stacklevel,
    )
    return False


def _events_row(idx, split, category_id, category_name, filename):
    """Return the events row describing one written image.

    ``identifier`` is the image's position in the split the source
    published, counted from zero.
    """
    folder = f"{category_id:03d}_{category_name}"
    return {
        "identifier": idx,
        "source_ref": f"{split}:{idx}",
        "image": filename,
        "database": "Food-101",
        "stim_file": f"stimuli/{split}/{folder}/{filename}",
        "split": split,
        "identity_folder": folder,
        "label": category_id,
        "category": category_name.replace("_", " "),
    }


def _write_stream_image(
    image, idx, label, split, stimuli_dir, category_name, index
):
    """Write a streamed image as the ``index``-th of its category.

    Returns its events row, or None when it could not be written as a
    JPEG.
    """
    from ..utils import write_jpeg

    # Save image
    category_dir = stimuli_dir / split / f"{label:03d}_{category_name}"
    category_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{index:06d}.jpg"
    if not write_jpeg(image, category_dir / filename, quality=95):
        return None
    return _events_row(idx, split, label, category_name, filename)


def _counted_categories(subset_config):
    """Select ``num_categories`` IDs, at random or from 0 upwards.

    A random selection draws from a generator seeded with
    ``random_seed``; the global ``random`` state is left as it was.

    Raises
    ------
    ValueError
        If ``num_categories`` is outside 1 to 101.
    """
    num_categories = category_count(
        subset_config.num_categories,
        FOOD101_DEFAULT_CATEGORIES,
        FOOD101_MAX_CATEGORY_ID + 1,
    )

    if subset_config.category_selection_mode == "random":
        # Use configurable random seed for reproducibility
        seed = getattr(subset_config, "random_seed", 42)
        generator = random.Random(seed)
        return sorted(generator.sample(range(101), num_categories))
    # Sequential selection
    return list(range(num_categories))


def _fill_counted_shortfall(subset_config, selected, existing):
    """Drop held categories from a counted selection and refill it.

    The shortfall is made up from the lowest categories neither set
    holds.

    Raises
    ------
    ValueError
        If too few categories remain outside the existing set for the
        count.
    """
    selected = [cat for cat in selected if cat not in existing]
    target = category_count(
        subset_config.num_categories,
        FOOD101_DEFAULT_CATEGORIES,
        FOOD101_MAX_CATEGORY_ID + 1,
    )
    needed = target - len(selected)
    if needed <= 0:
        return selected
    available = sorted(
        set(range(FOOD101_MAX_CATEGORY_ID + 1)) - set(existing) - set(selected)
    )
    if len(available) < needed:
        raise ValueError(
            f"num_categories={target} cannot be met: "
            f"{len(selected) + len(available)} categories remain "
            f"outside {subset_config.exclude_existing_dataset}"
        )
    return selected + available[:needed]


def _food101_info():
    """Return the catalogue entry describing Food-101."""
    return DatasetInfo(
        name="food101",
        description=(
            "Food-101 dataset: 101 food categories with 101,000 images. "
            "Each class has 750 training images and 250 test images."
        ),
        license="See Foodspotting terms of use",
        license_id="custom",
        license_url=(
            "https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/"
        ),
        homepage="https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/",
        citation=(
            "Bossard, Lukas and Guillaumin, Matthieu and Van Gool, Luc. "
            "Food-101 -- Mining Discriminative Components with "
            "Random Forests. "
            "European Conference on Computer Vision, 2014"
        ),
        size_gb=5.0,
        num_samples=101000,
        num_classes=101,
        modality="image",
        repo_id=REPO_ID,
        source_urls=("https://huggingface.co/datasets/ethz/food101",),
        # Bulk first: it is the default, and reading the
        # cached parquet is faster than walking the stream.
        source_ref_form="split-position",
        retrieval_modes=("bulk", "stream"),
        tasks=[
            "image-classification",
            "fine-grained-classification",
        ],
        tags=["food", "classification", "fine-grained", "culinary"],
        has_predefined_splits=True,
        # The names a caller may ask for. The mirror spells the
        # held-out half "validation"; _download_split maps onto
        # that, and advertising the mirror's spelling here offered
        # a name the resolver refuses.
        available_splits=list(FOOD101_SPLITS),
    )


@dataclass
class Food101SubsetConfig(SubsetConfig):
    """
    Subset configuration for Food-101.

    Attributes:
        splits: Which splits to download ('train', 'test', or a list
                like ['train', 'test'])
        num_categories: Number of categories to download (1-101);
                10 when unset and no categories are listed. Given
                beside a list of categories, it must equal their
                number.
        categories: Specific category indices or names to download
        files_per_category: Max files per category (None = all)
        total_files: Not applied by Food-101; None, the only value
                accepted, takes every file the other fields select.
        streaming: Use streaming mode (memory efficient)
        exclude_existing_dataset: Path to an existing dataset whose
                categories are excluded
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
    split_ratios: Optional[Dict[str, float]] = None  # Custom split ratios
    category_selection_mode: str = "sequential"  # "sequential" or "random"
    random_seed: Optional[int] = 42  # Seed for random category selection
    category_ids: Optional[List[int]] = None  # Specific category IDs (0-100)
    category_names: Optional[List[str]] = None  # Specific category names
    semantic_categories: Optional[List[str]] = None  # Semantic groups
    exclude_existing_dataset: Optional[str] = (
        None  # Exclude categories from existing dataset
    )

    def __post_init__(self) -> None:
        """Normalise the split fields and check the request.

        Raises
        ------
        ValueError
            If ``category_selection_mode`` names a mode this dataset
            does not implement, or :meth:`check_counts` refuses the
            counts.
        """
        super().__post_init__()
        require_choice(
            "category_selection_mode",
            self.category_selection_mode,
            CATEGORY_SELECTION_MODES,
        )
        self.check_counts()

    def check_counts(self) -> None:
        """Check the counts and limits this configuration holds.

        Raises
        ------
        ValueError
            If a count or limit is below one, ``total_files`` is
            given, or ``num_categories`` disagrees with the categories
            listed.
        """
        require_positive("num_categories", self.num_categories)
        require_positive("files_per_category", self.files_per_category)
        if self.total_files is not None:
            raise ValueError(
                f"total_files={self.total_files} is not applied by "
                f"Food-101 downloads. Pass None to take every file the "
                f"other fields select, or limit files_per_category."
            )
        field, listed = self._listed_categories()
        require_matching_count(self.num_categories, listed, field)

    def _listed_categories(self):
        """The field listing the categories, and how many it selects.

        ``(None, None)`` when the categories are counted.
        """
        return listed_categories(self, FOOD101_SEMANTIC_CATEGORIES, "Food-101")

    def selected_splits(self) -> List[str]:
        """The splits a download of this configuration reads.

        Both published splits when ``splits`` is unset.
        """
        splits = self.splits or list(FOOD101_SPLITS)
        return [splits] if isinstance(splits, str) else list(splits)

    def selected_category_count(self) -> int:
        """How many categories a download of this configuration takes.

        A list of categories is counted; otherwise ``num_categories``,
        or the default count when it is unset.

        Raises
        ------
        ValueError
            If ``num_categories`` is outside 1 to 101, or a semantic
            group is not one Food-101 defines.
        """
        _, listed = self._listed_categories()
        if listed is not None:
            return listed
        return category_count(
            self.num_categories,
            FOOD101_DEFAULT_CATEGORIES,
            FOOD101_MAX_CATEGORY_ID + 1,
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
            # Interpret as split name (e.g., "train")
            return cls(splits=spec)
        elif isinstance(spec, list):
            # List of splits (e.g., ["train", "test"])
            return cls(splits=spec)
        elif isinstance(spec, dict):
            return cls(**spec)
        else:
            raise ValueError(f"Unsupported subset specification: {spec}")

    def to_suffix(self, include_split: bool = True) -> str:
        """The directory-name fragment for this selection.

        Names the splits read, the semantic groups drawn from, the
        number of categories taken, the file limit, and streaming when
        it was asked for. A field left unset is named with the value a
        download uses for it.
        """
        parts = []
        if include_split:
            parts.append(split_entity(self.selected_splits()))
        if self.semantic_categories:
            parts.append(group_entity(self.semantic_categories))
        parts.append(f"cat-{self.selected_category_count()}")
        if self.files_per_category is not None:
            parts.append(f"fpc-{self.files_per_category}")
        if self.streaming:
            parts.append("stream")
        return "_".join(parts)


class Food101Downloader(BaseDatasetDownloader):
    """
    Downloader for Food-101 from Hugging Face.

    Download options:
    - Bulk or streaming downloads
    - Split selection (train/test or combinations)
    - Category selection (by count or specific categories)
    - Files per category limits
    - BIDS-inspired output structure
    """

    #: The configuration class this dataset selects by.
    subset_config_class = Food101SubsetConfig

    #: What Food-101 on Hugging Face calls a stimulus's category.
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
        Initialize Food-101 downloader.

        A configuration without a subset configuration is given the
        default ``Food101SubsetConfig()``: ten categories from both
        splits.

        Args:
            subset_spec: Simple specification for subset
            config: Full download configuration
            streaming: Use streaming mode (memory efficient)
            **kwargs: Additional config parameters
        """
        if subset_spec is not None:
            subset_config = Food101SubsetConfig.from_simple_spec(subset_spec)
            if config is None:
                config = DownloadConfig(subset_config=subset_config)
            else:
                config.subset_config = subset_config

        if config is None:
            config = DownloadConfig()
        if config.subset_config is None:
            config.subset_config = Food101SubsetConfig()

        apply_streaming(config, streaming, Food101SubsetConfig)
        apply_config_options(config, kwargs)

        info = _food101_info()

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
        """Get all 101 Food-101 category names, in label order.

        Reads the label names from the streaming handle for the Hugging
        Face mirror, which carries them without fetching any images.
        A sliced split such as ``train[:1]`` is resolved by downloading
        the split's parquet files and then slicing, so reading one
        row's metadata cost the whole training split.

        Returns
        -------
        list of str
            List of 101 Food-101 category names.

        Raises
        ------
        Exception
            Whatever the hub raises when the mirror cannot be reached.
        """
        from datasets import load_dataset

        # The streaming handle carries the label names without
        # fetching any of the images.
        dataset = load_dataset(
            REPO_ID,
            split="train",
            streaming=True,
            revision=self.source_revision,
        )
        return dataset.features["label"].names

    def _get_fallback_category_names(self) -> List[str]:
        """Fallback category names for Food-101 dataset."""
        return list(_FALLBACK_CATEGORY_NAMES)

    def _category_names_for(
        self, subset_config: Food101SubsetConfig
    ) -> List[str]:
        """Return the 101 category names in published order.

        Streaming configurations use the built-in names, so that
        resolving a category does not download dataset metadata.
        """
        if getattr(subset_config, "streaming", False):
            return self._get_fallback_category_names()
        return self.get_category_names()

    def _resolve_splits(self, subset_config: Food101SubsetConfig) -> List[str]:
        """Return the splits to download.

        ``splits`` names one or several. ``split`` is inherited from
        :class:`~dnndatasets.base.SubsetConfig` and names a single one.
        With neither given, both published splits are downloaded.

        Raises
        ------
        ValueError
            If a split is not one Food-101 publishes.
        """
        splits = subset_config.splits or subset_config.split
        if splits is None:
            return list(FOOD101_SPLITS)
        if isinstance(splits, str):
            splits = [splits]
        for split in splits:
            if split not in FOOD101_SPLITS:
                raise ValueError(
                    f"Food-101 split {split!r} not recognised; "
                    f"valid splits are {list(FOOD101_SPLITS)}."
                )
        return list(splits)

    def _resolve_category_selection(
        self, subset_config: Food101SubsetConfig
    ) -> List[int]:
        """Resolve category selection based on config parameters.

        Processes the subset configuration to determine which Food-101
        categories to include based on various selection criteria.

        Parameters
        ----------
        subset_config : Food101SubsetConfig
            Configuration object specifying category selection criteria.

        Returns
        -------
        list of int
            List of Food-101 category IDs (0-100) to download.

        Notes
        -----
        Selection priority:
        1. Specific category IDs if provided
        2. Specific category names, or `categories`, if provided
        3. Semantic categories if provided
        4. Random or sequential selection based on num_categories

        Raises
        ------
        ValueError
            If a named category is not one Food-101 publishes, or a
            category ID is outside 0 to 100.
        """
        # Priority 1: Use explicitly specified category IDs
        if subset_config.category_ids is not None:
            return category_ids(
                subset_config.category_ids,
                (),
                "Food-101",
                FOOD101_MAX_CATEGORY_ID,
            )

        # Priority 2: names, or the inherited `categories` field, which
        # takes either names or indices
        for named in (subset_config.category_names, subset_config.categories):
            if named is not None:
                names = self._category_names_for(subset_config)
                return category_ids(
                    named, names, "Food-101", FOOD101_MAX_CATEGORY_ID
                )

        # If semantic categories are provided
        if subset_config.semantic_categories is not None:
            streaming = getattr(subset_config, "streaming", False)
            return self._resolve_semantic_categories(
                subset_config.semantic_categories, streaming
            )

        # Default behavior: use num_categories with selection mode
        return _counted_categories(subset_config)

    def _resolve_semantic_categories(
        self, semantic_categories: List[str], streaming: bool = False
    ) -> List[int]:
        """Resolve semantic category names to category IDs.

        Converts high-level semantic category names (e.g., 'italian',
        'desserts') to the corresponding Food-101 class IDs.

        Parameters
        ----------
        semantic_categories : list of str
            List of semantic category names from FOOD101_SEMANTIC_CATEGORIES.
        streaming : bool, default=False
            Whether to use streaming mode (affects name resolution).

        Returns
        -------
        list of int
            Sorted list of unique Food-101 category IDs (0-100).

        Raises
        ------
        ValueError
            If a group is not one of FOOD101_SEMANTIC_CATEGORIES, or
            names a class Food-101 does not publish.
        """
        # Use fallback names for streaming to avoid downloading metadata
        if streaming:
            category_names = self._get_fallback_category_names()
        else:
            category_names = self.get_category_names()

        selected = set()
        for semantic_cat in semantic_categories:
            if semantic_cat not in FOOD101_SEMANTIC_CATEGORIES:
                raise ValueError(
                    f"'{semantic_cat}' is not a Food-101 group. The groups "
                    f"are {sorted(FOOD101_SEMANTIC_CATEGORIES)}."
                )
            group = FOOD101_SEMANTIC_CATEGORIES[semantic_cat]
            selected.update(
                category_ids(
                    group["categories"],
                    category_names,
                    "Food-101",
                    FOOD101_MAX_CATEGORY_ID,
                )
            )

        return sorted(selected)

    def _get_existing_food_categories(self, dataset_path: str) -> List[int]:
        """Get list of category IDs that exist in an existing Food-101 dataset.

        Scans a previously downloaded Food-101 dataset directory to identify
        which categories are already present.

        Parameters
        ----------
        dataset_path : str
            Path to existing Food-101 dataset directory.

        Returns
        -------
        list of int
            Sorted list of unique category IDs (0-100) found in the dataset.

        Raises
        ------
        FileNotFoundError
            If ``dataset_path`` does not exist.
        """
        dataset_dir = Path(dataset_path)
        if not dataset_dir.exists():
            raise FileNotFoundError(
                f"the dataset to exclude does not exist: {dataset_path}"
            )

        existing_categories = []
        category_names = self.get_category_names()

        # Look for directories that match Food-101 category names
        for item in dataset_dir.iterdir():
            if item.is_dir():
                # Check if directory name matches any category name
                for idx, cat_name in enumerate(category_names):
                    if (
                        item.name == cat_name
                        or item.name == f"{idx:03d}_{cat_name}"
                    ):
                        existing_categories.append(idx)
                        break

                # Also check for split subdirectories
                for split_dir in ["train", "test"]:
                    split_path = item / split_dir
                    if split_path.exists():
                        for cat_dir in split_path.iterdir():
                            if cat_dir.is_dir():
                                for idx, cat_name in enumerate(category_names):
                                    if (
                                        cat_dir.name == cat_name
                                        or cat_dir.name
                                        == f"{idx:03d}_{cat_name}"
                                    ):
                                        existing_categories.append(idx)
                                        break

        return sorted(list(set(existing_categories)))

    def _without_existing_categories(self, subset_config, selected_categories):
        """Hold out the categories an existing dataset already holds.

        Held-out analysis: the two sets must not overlap. A listed
        selection is returned as listed, and a listed category the
        existing set holds raises. A counted selection drops the held
        categories and makes up the shortfall from categories neither
        set holds.

        Raises
        ------
        ValueError
            If a listed category is held by the existing set, naming
            it, or too few categories remain for the count.
        """
        if not subset_config.exclude_existing_dataset:
            return selected_categories
        existing = self._get_existing_food_categories(
            subset_config.exclude_existing_dataset
        )
        if subset_config._listed_categories()[1] is not None:
            self._refuse_listed_existing(
                subset_config, selected_categories, existing
            )
            return selected_categories
        if existing:
            self.log(
                f"Excluding {len(existing)} categories from existing "
                f"dataset"
            )
            selected_categories = _fill_counted_shortfall(
                subset_config, selected_categories, existing
            )
            self.log(
                f"Selected {len(selected_categories)} non-overlapping "
                f"categories"
            )
        return selected_categories

    def _refuse_listed_existing(
        self, subset_config, selected_categories, existing
    ):
        """Refuse a listed category the existing set holds.

        Raises
        ------
        ValueError
            Naming every listed category the existing set holds.
        """
        held = sorted(set(selected_categories) & set(existing))
        if not held:
            return
        names = self._category_names_for(subset_config)
        raise ValueError(
            f"categories {[names[i] for i in held]} are listed, and "
            f"{subset_config.exclude_existing_dataset} already holds "
            f"them. Remove them from the list, or leave "
            f"exclude_existing_dataset unset."
        )

    def _describe_and_record(
        self,
        dataset_dir,
        subset_config,
        selected_categories,
        splits_to_process,
        events_data,
    ):
        """Write the description and one events file per split."""
        from ..bids import (
            create_dataset_description,
            create_events_files,
            write_dataset_description,
        )

        desc = create_dataset_description(
            name=self.info.name,
            description=self.info.description,
            authors=list(FOOD101_AUTHORS),
            license=self.info.stated_license,
            homepage=self.info.homepage,
            citation=self.info.citation,
            version=self.info.version,
            subset_info=(
                subset_info(
                    self.config.subset_config,
                    source_splits=self.source_splits,
                    item_selection=self._item_selection,
                    excluded_items=(len(self.excluded_item_refs) or None),
                )
                if self.config.subset_config
                else None
            ),
            generated_by=(
                generated_by(self.config.subset_config)
                if self.config.subset_config
                else None
            ),
            **source_version(REPO_ID, self.source_revision),
        )
        write_dataset_description(dataset_dir, desc)

        for split in splits_to_process:
            split_events = [e for e in events_data if e["split"] == split]
            if split_events:
                # Sort by class (identity_folder) then by identifier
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

    def _download_splits(
        self,
        splits_to_process,
        split_mapping,
        selected_categories,
        category_names,
        stimuli_dir,
        subset_config,
        events_data,
        total_downloaded,
    ):
        """Read each split, writing its images and events rows.

        ``events_data`` is appended to. ``total_downloaded`` comes
        in as the running total and comes back with this call's
        images added, alongside how many were skipped.
        """
        skipped = 0
        for split in splits_to_process:
            hf_split = split_mapping.get(split, split)

            self.log(f"Processing {split} split...")
            self.log(f"  Streaming mode: {subset_config.streaming}")

            split_events, downloaded_count, split_skipped = self._read_split(
                split,
                hf_split,
                stimuli_dir,
                selected_categories,
                category_names,
                subset_config,
            )
            skipped += split_skipped
            events_data.extend(split_events)
            total_downloaded += downloaded_count
        return total_downloaded, skipped

    def _read_split(
        self,
        split,
        hf_split,
        stimuli_dir,
        selected_categories,
        category_names,
        subset_config,
    ):
        """Stream or materialise one split and write what it keeps.

        Returns the split's events rows, how many images were
        written, and how many could not be.
        """
        from datasets import load_dataset

        if subset_config.streaming:
            # Optimized streaming like ImageNet1K - no cache_dir
            self.log("  Using streaming download (no parquet cache)...")
            dataset = load_dataset(
                REPO_ID,
                split=hf_split,
                streaming=True,
                revision=self.source_revision,
            )
            return self._download_streaming_split_optimized(
                dataset,
                split,
                stimuli_dir,
                selected_categories,
                category_names,
                subset_config,
            )
        self.log("  Using bulk download (with parquet cache)...")
        dataset = load_dataset(
            REPO_ID,
            split=hf_split,
            revision=self.source_revision,
        )
        split_events, downloaded_count = self._download_bulk_split(
            dataset,
            split,
            stimuli_dir,
            selected_categories,
            category_names,
            subset_config,
        )
        return split_events, downloaded_count, 0

    def _resolve_subset_config(
        self,
        splits,
        num_categories,
        categories,
        files_per_category,
        streaming,
    ):
        """Settle what the request asks for.

        The method's own arguments override whatever the config
        already held, and the defaults (both splits, ten
        categories) apply only where nothing was asked.
        """
        # Initialize or retrieve subset configuration
        if hasattr(self.config, "subset_config") and self.config.subset_config:
            subset_config = self.config.subset_config
        else:
            subset_config = Food101SubsetConfig()
            self.config.subset_config = subset_config

        # Update subset config from method parameters (override existing)
        if splits is not None:
            subset_config.splits = splits
        if num_categories is not None:
            subset_config.num_categories = num_categories
        if categories is not None:
            subset_config.categories = categories
        if files_per_category is not None:
            subset_config.files_per_category = files_per_category
        if streaming is not None:
            subset_config.streaming = streaming

        self._with_defaults(subset_config)
        subset_config.check_counts()
        return subset_config

    def _with_defaults(
        self, subset_config: Food101SubsetConfig
    ) -> Food101SubsetConfig:
        """Fill in the selection a download applies where none was asked.

        Both splits and ten categories. ``num_categories`` also names
        the output directory, so it is left unset whenever the
        categories were chosen some other way. ``subset_config`` is
        updated and returned.

        Raises
        ------
        ValueError
            If a split is not one Food-101 publishes.
        """
        subset_config.splits = self._resolve_splits(subset_config)
        if subset_config.num_categories is None and not any(
            (
                subset_config.categories,
                subset_config.category_ids,
                subset_config.category_names,
                subset_config.semantic_categories,
            )
        ):
            subset_config.num_categories = FOOD101_DEFAULT_CATEGORIES
        return subset_config

    def _naming_subset_config(self) -> Food101SubsetConfig:
        """The subset configuration as a download settles it.

        A copy of this dataset's own subset configuration, or a default
        one where none was given, with the splits and the category
        count :meth:`_with_defaults` applies and ``streaming`` stating
        the resolved retrieval mode. The configuration itself is left
        as the caller passed it, so the directory named before a
        download is the one the download writes, and a request reaching
        the dataset through the generic configuration is named as the
        same request given in Food-101's own.

        Raises
        ------
        ValueError
            If a split is not one Food-101 publishes, or the retrieval
            mode is not one the source supports.
        """
        subset_config = super()._naming_subset_config()
        if subset_config is None:
            named = Food101SubsetConfig()
        else:
            named = copy.copy(subset_config)
        named.streaming = self.resolve_retrieval_mode() == "stream"
        return self._with_defaults(named)

    def _download_result(
        self,
        dataset_dir,
        total_downloaded,
        skipped,
        selected_categories,
        category_names,
        splits_to_process,
    ):
        """What the download reports to its caller.

        The categories are identified by name.
        """
        return {
            "status": "success",
            "dataset_dir": str(dataset_dir),
            "num_images": total_downloaded,
            "skipped_entries": skipped,
            "num_categories": len(selected_categories),
            "categories": [category_names[i] for i in selected_categories],
            "splits": splits_to_process,
        }

    def download(
        self,
        output_dir: Optional[Union[str, Path]] = None,
        splits: Optional[Union[str, List[str]]] = None,
        num_categories: Optional[int] = None,
        categories: Optional[Union[List[int], List[str]]] = None,
        files_per_category: Optional[int] = None,
        streaming: Optional[bool] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Download the Food-101 dataset with the given options.

        Args:
            output_dir: Directory to save the dataset
            splits: Which splits to download ('train', 'test', or
                ['train', 'test'])
            num_categories: Number of categories to download (default: 10)
            categories: Specific categories to download (names or indices)
            files_per_category: Limit files per category
            streaming: Use streaming mode for memory efficiency
            **kwargs: Additional parameters

        Returns:
            Dictionary with download results and metadata
        """
        # Apply output directory override if provided
        if output_dir:
            self.config.data_dir = output_dir

        subset_config = self._resolve_subset_config(
            splits,
            num_categories,
            categories,
            files_per_category,
            streaming,
        )

        # Resolve which categories to download
        selected_categories = self._resolve_category_selection(subset_config)
        # Handle incremental downloads: exclude categories from existing
        # dataset
        selected_categories = self._without_existing_categories(
            subset_config, selected_categories
        )

        # Check if dataset already exists
        if not self.check_existing_dataset():
            dataset_path = self.get_dataset_dir()
            return {
                "status": "exists",
                "dataset_dir": str(dataset_path),
                "message": "Dataset already exists",
            }

        return self._download_selected(subset_config, selected_categories)

    def _download_selected(self, subset_config, selected_categories):
        """Write the selected categories of every requested split.

        Also writes the dataset description and events files, and
        returns the result ``download`` reports.
        """
        from PIL import Image  # noqa: F401
        from dnndatasets.bids import create_bids_structure

        self.log("Loading Food-101 dataset from Hugging Face...")

        # Get the dataset directory path and create BIDS structure
        dataset_dir = self.get_dataset_dir()
        structure = create_bids_structure(dataset_dir, create_stimuli_dir=True)
        stimuli_dir = structure["stimuli"]

        # Determine splits to process
        splits_to_process = subset_config.splits
        if isinstance(splits_to_process, str):
            splits_to_process = [splits_to_process]

        category_names = self._category_names_for(subset_config)

        # Track events data for BIDS TSV files. The skipped count is the
        # images no split could write, summed across them.
        events_data = []
        total_downloaded, skipped = self._download_splits(
            splits_to_process,
            # Map Food-101 splits to HF dataset splits
            _SPLIT_MAPPING,
            selected_categories,
            category_names,
            stimuli_dir,
            subset_config,
            events_data,
            0,
        )

        # Create BIDS metadata and the events files for each split
        self._describe_and_record(
            dataset_dir,
            subset_config,
            selected_categories,
            splits_to_process,
            events_data,
        )

        self.log(
            f"Successfully downloaded {total_downloaded} images to "
            f"{dataset_dir}"
        )

        warn_about_skipped(skipped, total_downloaded + skipped)

        return self._download_result(
            dataset_dir,
            total_downloaded,
            skipped,
            selected_categories,
            category_names,
            splits_to_process,
        )

    def _download_bulk_split(
        self,
        dataset,
        split: str,
        stimuli_dir: Path,
        selected_categories: List[int],
        category_names: List[str],
        subset_config: Food101SubsetConfig,
    ) -> tuple:
        """Download a split in bulk mode, non-streaming.

        Parameters
        ----------
        dataset : Dataset
            Hugging Face dataset object for the split.
        split : str
            Split name ('train' or 'test').
        stimuli_dir : Path
            Base directory for stimuli files.
        selected_categories : list of int
            Category IDs to download.
        category_names : list of str
            Full list of category names.
        subset_config : Food101SubsetConfig
            Configuration with download limits.

        Returns
        -------
        tuple of (list, int)
            - events_data : list of dict with BIDS event information
            - downloaded_count : int, number of images downloaded
        """
        split_limit = split_file_limits(subset_config).get(split)
        positions = self._bulk_positions(
            dataset, split, selected_categories, split_limit, subset_config
        )
        return self._write_bulk_items(
            dataset,
            positions,
            split,
            stimuli_dir,
            selected_categories,
            category_names,
            split_limit,
        )

    def _bulk_positions(
        self, dataset, split, selected_categories, split_limit, subset_config
    ):
        """Return the positions a materialised split is read at, sorted.

        Draws ``split_limit`` items per selected class under the seed,
        or every item where it is None, leaving out excluded items, and
        records the item selection as seeded.
        """
        # A materialised split answers for its label column at once,
        # so which items each class contributes is settled under the
        # seed before anything is read, and only the chosen rows are
        # read. The images of the rest are never decoded. The
        # positions are positions in the split the source published,
        # which is what an events row records.
        positions = sorted(
            positions_to_read(
                dataset["label"],
                selected_categories,
                split_limit,
                getattr(subset_config, "random_seed", None),
                exclude=excluded_positions(self.excluded_item_refs, split),
            )
        )
        self._item_selection = "seeded"
        return positions

    def _write_bulk_items(
        self,
        dataset,
        positions,
        split,
        stimuli_dir,
        selected_categories,
        category_names,
        split_limit,
    ):
        """Write the images at ``positions``, at most the limit per class.

        Returns the events rows and how many images were written.
        """
        category_counts = {cat_id: 0 for cat_id in selected_categories}
        downloaded_count = 0
        events_data = []

        for idx, item in zip(positions, dataset.select(positions)):
            category_id = item["label"]

            if split_limit and category_counts[category_id] >= split_limit:
                continue

            category_name = category_names[category_id]
            filename = f"{category_counts[category_id]:06d}.jpg"
            if not _save_pil_image(
                item["image"],
                stimuli_dir / split / f"{category_id:03d}_{category_name}",
                filename,
                stacklevel=4,
            ):
                continue

            category_counts[category_id] += 1
            downloaded_count += 1

            # Add to events data
            events_data.append(
                _events_row(idx, split, category_id, category_name, filename)
            )

            if downloaded_count % 100 == 0:
                self.log(f"  Downloaded {downloaded_count} images...")

        return events_data, downloaded_count

    def _read_streaming_samples(
        self,
        category_counts,
        category_names,
        dataset,
        events_data,
        progress_interval,
        selected_categories,
        split,
        split_limit,
        stimuli_dir,
        downloaded_count,
        skipped,
    ):
        """Read the stream, writing the images the request keeps.

        Returns when every selected category has its limit, or
        when the stream ends.
        """
        last_progress_time = time.time()
        for idx, sample in enumerate(dataset):
            last_progress_time = self._log_stream_rate(
                idx + 1, last_progress_time, progress_interval
            )

            # Check if all categories are complete
            if self._stream_complete(
                selected_categories, category_counts, split_limit
            ):
                return events_data, downloaded_count, skipped

            label = sample["label"]
            image = sample["image"]

            # Skip if category not selected
            if label not in selected_categories:
                continue

            # Check category limit
            if split_limit and category_counts.get(label, 0) >= split_limit:
                continue

            row = _write_stream_image(
                image,
                idx,
                label,
                split,
                stimuli_dir,
                category_names[label],
                category_counts[label],
            )
            if row is None:
                skipped += 1
                continue

            category_counts[label] += 1
            downloaded_count += 1

            # Add to events data for BIDS TSV files
            events_data.append(row)

            if downloaded_count % 50 == 0:
                cats_with_data = len(
                    [c for c in category_counts.values() if c > 0]
                )
                self.log(
                    f"    Downloaded {downloaded_count} images "
                    f"({cats_with_data} categories)"
                )
        return events_data, downloaded_count, skipped

    def _log_stream_rate(
        self, samples_processed, last_progress_time, progress_interval
    ):
        """Log the read rate every ``progress_interval`` samples.

        Returns the time the next rate is measured from.
        """
        if samples_processed % progress_interval != 0:
            return last_progress_time
        current_time = time.time()
        elapsed = current_time - last_progress_time
        rate = samples_processed / elapsed if elapsed > 0 else 0
        self.log(
            f"    Processed {samples_processed} samples "
            f"({rate:.1f} samples/sec)"
        )
        return current_time

    def _stream_complete(self, selected_categories, category_counts, limit):
        """Whether every selected category has ``limit`` images.

        Logs when it has. Without a limit, never complete.
        """
        if not limit:
            return False
        sufficient_cats = [
            cat
            for cat in selected_categories
            if category_counts.get(cat, 0) >= limit
        ]
        if len(sufficient_cats) == len(selected_categories):
            self.log(
                f"  ✅ All {len(selected_categories)} categories complete!"
            )
            return True
        return False

    def _download_streaming_split_optimized(
        self,
        dataset,
        split: str,
        stimuli_dir: Path,
        selected_categories: List[int],
        category_names: List[str],
        subset_config: Food101SubsetConfig,
    ) -> tuple:
        """Optimized streaming download like ImageNet1K.

        Memory-efficient streaming mode that downloads only needed images
        without loading the entire dataset into memory.

        Parameters
        ----------
        dataset : IterableDataset
            Hugging Face streaming dataset for the split.
        split : str
            Split name ('train' or 'test').
        stimuli_dir : Path
            Base directory for stimuli files.
        selected_categories : list of int
            Category IDs to download.
        category_names : list of str
            Full list of category names.
        subset_config : Food101SubsetConfig
            Configuration with download limits and ratios.

        Returns
        -------
        tuple of (list, int, int)
            - events_data : list of dict with BIDS event information
            - downloaded_count : int, number of images downloaded
            - skipped : int, number of images that could not be written

        Notes
        -----
        Automatically stops when all categories have reached their target
        number of files per category.
        """
        category_counts = {cat_id: 0 for cat_id in selected_categories}
        split_limit = split_file_limits(subset_config).get(split)
        self._item_selection = "source-order"

        self.log(f"  Streaming {split} split...")
        if split_limit:
            self.log(f"  Target: {split_limit} images per category")
            self.log(
                f"  Expected total: "
                f"{len(selected_categories) * split_limit} images"
            )

        # Events rows, images written, and images a hub row could not
        # yield as a JPEG all start empty; the last is counted so the
        # caller can report it. Progress is logged every 100 samples.
        return self._read_streaming_samples(
            category_counts,
            category_names,
            dataset,
            [],
            100,
            selected_categories,
            split,
            split_limit,
            stimuli_dir,
            0,
            0,
        )


#: Fields whose None, passed by the helper, means "not given": the
#: subset configuration's own default applies.
_DEFAULTED_FIELDS = ("category_selection_mode", "random_seed")


def _food101_subset_config(**fields):
    """Return a Food-101 subset configuration holding ``fields``.

    A ``category_selection_mode`` or ``random_seed`` of None leaves
    the configuration's own default in place.
    """
    # Food101SubsetConfig defaults category_selection_mode to
    # "sequential" and random_seed to 42. Passing None replaces
    # those defaults, so a field the caller left unset is not passed.
    given = {
        name: value
        for name, value in fields.items()
        if not (name in _DEFAULTED_FIELDS and value is None)
    }
    return Food101SubsetConfig(**given)


def get_food101_config(
    data_dir: Union[str, Path] = "./dnndatasets",
    subset_config: Optional[Food101SubsetConfig] = None,
    splits: Optional[Union[str, List[str]]] = None,
    num_categories: Optional[int] = None,
    categories: Optional[Union[List[int], List[str]]] = None,
    files_per_category: Optional[int] = None,
    streaming: bool = False,
    random_seed: Optional[int] = None,
    exclude_existing_dataset: Optional[str] = None,
    category_names: Optional[List[str]] = None,
    category_ids: Optional[List[int]] = None,
    category_selection_mode: Optional[str] = None,
    semantic_categories: Optional[List[str]] = None,
    split_ratios: Optional[Dict[str, float]] = None,
    **kwargs,
) -> DownloadConfig:
    """Create a Food-101 download configuration.

    Args:
        data_dir: Directory to save dataset
        subset_config: Pre-configured subset settings
        splits: Dataset splits to download ('train', 'test', or list);
            both published splits when not given
        num_categories: Number of categories to download (1-101)
        categories: Specific category names or indices
        files_per_category: Maximum files per category
        streaming: Use streaming mode for memory efficiency
        random_seed: Seed for the 'random' category selection and, in
            bulk mode, the draw of items within each category; the
            subset configuration's default, 42, when not given
        exclude_existing_dataset: Path to existing dataset to exclude
            categories from
        category_names: Category names to download
        category_ids: Category indices (0-100) to download
        category_selection_mode: How categories are chosen when
            ``num_categories`` is set: 'sequential' or 'random'
        semantic_categories: Semantic groups to draw categories from
        split_ratios: Share of ``files_per_category`` each split takes
        **kwargs: Passed to DownloadConfig

    Returns:
        DownloadConfig for Food-101 dataset
    """
    if subset_config is None:
        subset_config = _food101_subset_config(
            category_selection_mode=category_selection_mode,
            splits=splits or list(FOOD101_SPLITS),
            num_categories=num_categories,
            categories=categories,
            files_per_category=files_per_category,
            streaming=streaming,
            random_seed=random_seed,
            exclude_existing_dataset=exclude_existing_dataset,
            category_names=category_names,
            category_ids=category_ids,
            semantic_categories=semantic_categories,
            split_ratios=split_ratios,
        )

    return DownloadConfig(
        data_dir=data_dir, subset_config=subset_config, **kwargs
    )
