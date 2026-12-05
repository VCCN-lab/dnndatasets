"""
Data Loading Utilities for DNNDatasets

This module provides classes and functions for loading DNNDatasets
into PyTorch and TensorFlow training pipelines.

Example usage:
    >>> from dnndatasets.data_loaders import DNNDatasetLoader
    >>>
    >>> # Load dataset information
    >>> loader = DNNDatasetLoader(
    ...     './dnndatasets/ds-digiface1m72_subset-0to2000'
    ... )
    >>> print(loader.info)
    >>>
    >>> # Get PyTorch dataset
    >>> torch_dataset = loader.get_pytorch_dataset(split='train')
    >>>
    >>> # Get TensorFlow dataset
    >>> tf_dataset = loader.get_tensorflow_dataset(
    ...     split='train', batch_size=32
    ... )
"""

import importlib.util
import json
from importlib import import_module
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple, Union, Callable

import pandas as pd

#: Where a row's class lives, most specific first. ``label`` and
#: ``target`` are numeric and are what a model is trained against;
#: the rest name the class. ``identifier`` is absent from this list:
#: it is the item's position in the source split, unique per row and
#: written by every dataset.
LABEL_COLUMNS = (
    "label",
    "target",
    "category",
    "class_name",
    "class",
    "labels",
    "supercategory",
)

TORCH_EXTRA_HINT = (
    "PyTorch is required for get_pytorch_dataset() and "
    "create_pytorch_dataloader(), and is an optional dependency: "
    "install it with `uv sync --extra torch`."
)

TENSORFLOW_EXTRA_HINT = (
    "TensorFlow is required for get_tensorflow_dataset(), and is an "
    "optional dependency: install it with `uv sync --extra "
    "tensorflow`."
)


def _require_torch() -> None:
    """Say how to install PyTorch when it is absent.

    Only the two PyTorch loaders reach for it, so it is an extra.
    Whether it is installed is answerable without raising,
    so the gate asks and then raises on its own terms.

    Raises
    ------
    ImportError
        If PyTorch is not installed.
    """
    if importlib.util.find_spec("torch") is None:
        raise ImportError(TORCH_EXTRA_HINT)


def _require_tensorflow() -> Any:
    """Return the TensorFlow module, or say how to install it.

    Whether a module is installed is answerable without raising, so
    the gate asks and then raises on its own terms.

    Raises
    ------
    ImportError
        If TensorFlow is not installed.
    """
    if importlib.util.find_spec("tensorflow") is None:
        raise ImportError(TENSORFLOW_EXTRA_HINT)
    return import_module("tensorflow")


class _EventsImageDataset:
    """Images and label indices of one split, read through a loader.

    Combined with ``torch.utils.data.Dataset`` in
    ``DNNDatasetLoader.get_pytorch_dataset``.
    """

    def __init__(
        self,
        loader: "DNNDatasetLoader",
        split: str,
        transform: Optional[Callable],
        target_transform: Optional[Callable],
        return_path: bool,
    ):
        """Read the events, image paths, labels and label mapping of
        ``split`` from ``loader``.
        """
        self.loader = loader
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.return_path = return_path

        # Load data
        self.events = loader.load_events(split)
        self.image_paths = loader.get_image_paths(split)
        self.labels = loader.get_labels(split).values
        self.label_to_idx = loader.get_label_mapping(split)

    def __len__(self):
        """Return the number of events in the split."""
        return len(self.events)

    def __getitem__(self, idx):
        """Return the image and label index at ``idx``.

        Each is transformed when a transform is given, and the
        image path follows when ``return_path`` is set.
        """
        from PIL import Image

        # Load image
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert("RGB")

        # Apply image transform
        if self.transform:
            image = self.transform(image)

        # Get label and convert to index
        label = self.labels[idx]
        label_idx = self.label_to_idx[label]

        # Apply label transform
        if self.target_transform:
            label_idx = self.target_transform(label_idx)

        if self.return_path:
            return image, label_idx, str(image_path)
        else:
            return image, label_idx


def _tf_preprocessor(
    tf: Any, image_size: Tuple[int, int], augment: bool, normalize: bool
) -> Callable:
    """Return the function that reads one image for a TensorFlow pipeline.

    Parameters
    ----------
    tf : module
        The TensorFlow module.
    image_size : Tuple[int, int]
        Target image size (height, width).
    augment : bool
        Whether to apply random flips, brightness and contrast.
    normalize : bool
        Whether to scale pixel values to [0, 1].

    Returns
    -------
    Callable
        Function mapping a (path, label) pair to an (image, label) pair.
    """

    def load_and_preprocess(path, label):
        """Read and decode one image for the TensorFlow pipeline.

        Mapped over the dataset, so it works on tensors: the
        extension is matched with ``tf.strings``
        because ``path`` is a tensor at graph construction time.
        """
        # Load image
        image = tf.io.read_file(path)

        # Decode based on extension (use tf.strings for tensor operations)
        is_png = tf.strings.regex_full_match(
            tf.strings.lower(path), r".*\.png$"
        )
        image = tf.cond(
            is_png,
            lambda: tf.image.decode_png(image, channels=3),
            lambda: tf.image.decode_jpeg(image, channels=3),
        )

        # Resize
        image = tf.image.resize(image, image_size)

        # Data augmentation (only for training)
        if augment:
            image = tf.image.random_flip_left_right(image)
            image = tf.image.random_brightness(image, 0.2)
            image = tf.image.random_contrast(image, 0.8, 1.2)

        # Normalize
        if normalize:
            image = tf.cast(image, tf.float32) / 255.0

        return image, label

    return load_and_preprocess


class DNNDatasetInfo:
    """Container for dataset metadata and information.

    This class loads and provides access to dataset metadata from
    the dataset_description.json files written here. It automatically
    lists a split for every events file the set holds.

    Parameters
    ----------
    dataset_dir : str or Path
        Path to the dataset directory containing
        dataset_description.json.

    Attributes
    ----------
    dataset_dir : Path
        Path to the dataset directory.
    metadata : dict
        Complete metadata from dataset_description.json.
    name : str
        Dataset name from metadata.
    description : str
        Dataset description from metadata.
    bids_version : str
        BIDS version used for dataset structure.
    license : str
        Dataset license information.
    authors : list
        List of dataset authors.
    subset_info : dict
        Information about dataset subsetting (if applicable).
    available_splits : list
        Sorted split names, one per events file (e.g.,
        ['all', 'train', 'validation']).

    Raises
    ------
    FileNotFoundError
        If dataset_description.json is not found in the dataset directory.

    Examples
    --------
    >>> info = DNNDatasetInfo('./dnndatasets/ds-imagenet1k_split-train_cat-10')
    >>> print(info.name)
    'imagenet1k'
    >>> print(info.available_splits)
    ['all', 'train']
    >>> print(info.subset_info)
    {'num_categories': 10, 'files_per_category': 50}
    """

    def __init__(self, dataset_dir: Union[str, Path]):
        """
        Load dataset metadata from BIDS dataset_description.json.

        Parameters
        ----------
        dataset_dir : str or Path
            Path to the dataset directory.

        Raises
        ------
        FileNotFoundError
            If dataset_description.json is not found.
        """
        self.dataset_dir = Path(dataset_dir)
        self._load_metadata()
        self._load_available_splits()

    def _load_metadata(self):
        """Load dataset_description.json metadata."""
        desc_file = self.dataset_dir / "dataset_description.json"

        if not desc_file.exists():
            raise FileNotFoundError(
                f"Dataset description not found: {desc_file}. "
                f"Is this a valid DNNDatasets directory?"
            )

        with open(desc_file, "r") as f:
            self.metadata = json.load(f)

        # Extract common fields
        self.name = self.metadata.get("Name", "unknown")
        self.description = self.metadata.get("Description", "")
        self.bids_version = self.metadata.get("BIDSVersion", "")
        self.license = self.metadata.get("License", "")
        self.authors = self.metadata.get("Authors", [])
        self.subset_info = self.metadata.get("SubsetInfo", {})

    def _load_available_splits(self):
        """List a split for every events file the set holds.

        ``events_<split>.tsv`` names the split ``<split>``, whatever it
        is called, and a combined ``events.tsv`` names the split
        'all'. Each split is listed once, in sorted order.
        """
        splits = {
            path.name[len("events_") : -len(".tsv")]
            for path in self.dataset_dir.glob("events_*.tsv")
        }
        if (self.dataset_dir / "events.tsv").exists():
            splits.add("all")
        self.available_splits = sorted(splits)

    def __repr__(self):
        """Return the name, description, splits and subset information."""
        return (
            f"DNNDatasetInfo(\n"
            f"  name='{self.name}',\n"
            f"  description='{self.description}',\n"
            f"  splits={self.available_splits},\n"
            f"  subset_info={self.subset_info}\n"
            f")"
        )


class DNNDatasetLoader:
    """
    Main loader class for DNNDatasets with support for PyTorch and TensorFlow.

    This class provides a unified interface for loading DNNDatasets and
    creating framework-specific dataset objects. It reads the layout written
    here, with any split names, and provides methods that hand the
    data to deep learning frameworks.

    Parameters
    ----------
    dataset_dir : str or Path
        Path to the BIDS-formatted dataset directory.

    Attributes
    ----------
    dataset_dir : Path
        Path to the dataset directory.
    info : DNNDatasetInfo
        Dataset metadata and information object.

    Raises
    ------
    FileNotFoundError
        If the dataset directory does not exist.

    Examples
    --------
    Basic usage:

    >>> loader = DNNDatasetLoader(
    ...     './dnndatasets/ds-digiface1m72_subset-0to2000'
    ... )
    >>> print(loader.info)
    >>> print(f"Available splits: {loader.info.available_splits}")

    Load events data:

    >>> events = loader.load_events('train')
    >>> print(f"Total images: {len(events)}")
    >>> print(events.head())

    Create PyTorch dataset:

    >>> from torchvision import transforms
    >>> transform = transforms.Compose([
    ...     transforms.Resize(256),
    ...     transforms.CenterCrop(224),
    ...     transforms.ToTensor(),
    ...     transforms.Normalize(mean=[0.485, 0.456, 0.406],
    ...                        std=[0.229, 0.224, 0.225])
    ... ])
    >>>
    >>> torch_dataset = loader.get_pytorch_dataset(
    ...     split='train',
    ...     transform=transform
    ... )
    >>>
    >>> from torch.utils.data import DataLoader
    >>> dataloader = DataLoader(torch_dataset, batch_size=32, shuffle=True)

    Create TensorFlow dataset:

    >>> tf_dataset = loader.get_tensorflow_dataset(
    ...     split='train',
    ...     batch_size=32,
    ...     shuffle=True
    ... )
    >>> for images, labels in tf_dataset.take(1):
    ...     print(f"Batch shape: {images.shape}")

    Load complete dataset in the Hugging Face format:

    >>> dataset = loader.load_dataset(split='all')
    >>> print(dataset.keys())  # ['images', 'events', 'label_map']
    """

    def __init__(self, dataset_dir: Union[str, Path]):
        """
        Initialize the dataset loader.

        Parameters
        ----------
        dataset_dir : str or Path
            Path to the dataset directory.

        Raises
        ------
        FileNotFoundError
            If the dataset directory does not exist.
        """
        self.dataset_dir = Path(dataset_dir)

        if not self.dataset_dir.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {self.dataset_dir}"
            )

        # Load dataset information
        self.info = DNNDatasetInfo(self.dataset_dir)

        # Cache for loaded events data
        self._events_cache: Dict[str, pd.DataFrame] = {}

    def load_events(
        self, split: Optional[str] = None, force_reload: bool = False
    ) -> pd.DataFrame:
        """
        Load the events file of a split.

        This method reads these file naming patterns:

        1. **Split-specific files**: ``events_<split>.tsv`` for any
           split name, such as events_train.tsv or events_fold-1.tsv.
           - Use ``split='train'`` to load events_train.tsv

        2. **Combined file**: events_all.tsv, or events.tsv where the
           set holds no events_all.tsv.
           - Use ``split='all'`` or ``split=None`` to load it

        A named split reads ``events_{split}.tsv`` and nothing else.

        Args:
            split: Dataset split ('train', 'fold-1', 'all', etc.)
                   None reads the split 'all'.
            force_reload: If True, reload from disk even if cached

        Returns:
            DataFrame containing the events data

        Raises:
            FileNotFoundError: If the events file of the split does not
                exist; the message names the splits the set holds
            ValueError: If 'all' is asked for and the set holds both
                events_all.tsv and events.tsv

        Examples:
            >>> loader = DNNDatasetLoader('./dnndatasets/ds-dataset')
            >>>
            >>> # Load split-specific file (if it exists)
            >>> train_events = loader.load_events('train')
            >>> val_events = loader.load_events('val')
            >>>
            >>> # Load the combined split
            >>> all_events = loader.load_events('all')
            >>> # or
            >>> all_events = loader.load_events()
        """
        # Default to 'all' if split is None
        if split is None:
            split = "all"

        # Check cache
        if split in self._events_cache and not force_reload:
            return self._events_cache[split]

        # Load the events file
        events = pd.read_csv(self._events_file(split), sep="\t")
        self._events_cache[split] = events

        return events

    def _events_file(self, split: str) -> Path:
        """Return the events file of ``split``.

        Parameters
        ----------
        split : str
            Split name. 'all' reads ``events_all.tsv`` where the set
            holds it, and the combined ``events.tsv`` otherwise.

        Returns
        -------
        Path
            Path to the existing events file.

        Raises
        ------
        FileNotFoundError
            If the events file of the split does not exist. The
            message names the splits the set holds.
        ValueError
            If 'all' is asked for and the set holds both
            ``events_all.tsv`` and ``events.tsv``.
        """
        if split == "all":
            events_file = self._combined_events_file()
        else:
            events_file = self.dataset_dir / f"events_{split}.tsv"
        if not events_file.exists():
            raise FileNotFoundError(
                f"Events file not found for split '{split}': "
                f"{events_file}. Available splits: "
                f"{self.info.available_splits}."
            )
        return events_file

    def _combined_events_file(self) -> Path:
        """Return the file the split 'all' is read from.

        Returns
        -------
        Path
            ``events_all.tsv`` where the set holds it, and
            ``events.tsv`` otherwise, whether or not that exists.

        Raises
        ------
        ValueError
            If the set holds both files, since either could be the
            split 'all'.
        """
        named = self.dataset_dir / "events_all.tsv"
        combined = self.dataset_dir / "events.tsv"
        if named.exists() and combined.exists():
            raise ValueError(
                f"{self.dataset_dir} holds both {named.name} and "
                f"{combined.name}, and either could be the split "
                f"'all'. Remove the one that does not belong to the set."
            )
        return named if named.exists() else combined

    def get_image_paths(self, split: str = "train") -> List[Path]:
        """
        Get list of all image paths for a split.

        Args:
            split: Dataset split

        Returns:
            List of absolute paths to images
        """
        events = self.load_events(split)
        return [self.dataset_dir / path for path in events["stim_file"]]

    def get_labels(self, split: str = "train") -> pd.Series:
        """
        Get labels (identifiers/categories) for a split.

        Args:
            split: Dataset split

        Returns:
            Series containing labels
        """
        events = self.load_events(split)

        for col in LABEL_COLUMNS:
            if col in events.columns:
                return events[col]

        raise ValueError(
            f"No class column in the events file: none of "
            f"{list(LABEL_COLUMNS)} is present, and 'identifier' "
            f"holds the item's position in the source. Available "
            f"columns: {events.columns.tolist()}"
        )

    def get_label_mapping(self, split: str = "train") -> Dict[Any, int]:
        """
        Create mapping from label to integer index.

        Args:
            split: Dataset split

        Returns:
            Dictionary mapping original labels to integer indices
        """
        labels = self.get_labels(split)
        unique_labels = sorted(labels.unique())
        return {label: idx for idx, label in enumerate(unique_labels)}

    def get_pytorch_dataset(
        self,
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        return_path: bool = False,
    ):
        """
        Create a PyTorch Dataset object.

        Args:
            split: Dataset split
            transform: Optional transform to apply to images
            target_transform: Optional transform to apply to labels
            return_path: If True, also return the image path

        Returns:
            PyTorchDataset instance

        Raises:
            ImportError: If PyTorch is not installed.

        """
        _require_torch()

        from torch.utils.data import Dataset

        class PyTorchDataset(_EventsImageDataset, Dataset):
            """A ``torch.utils.data.Dataset`` over a constructed set.

            Reads through the loader, so the events file stays the
            authority on what the dataset
            contains. Defined inside the method because ``Dataset``
            is only importable when torch is installed.
            """

        return PyTorchDataset(
            self, split, transform, target_transform, return_path
        )

    def get_tensorflow_dataset(
        self,
        split: str = "train",
        batch_size: int = 32,
        shuffle: bool = True,
        image_size: Tuple[int, int] = (224, 224),
        normalize: bool = True,
        augment: bool = False,
    ):
        """
        Create a TensorFlow Dataset object.

        Args:
            split: Dataset split
            batch_size: Batch size
            shuffle: Whether to shuffle the dataset
            image_size: Target image size (height, width)
            normalize: Whether to normalize images to [0, 1]
            augment: Whether to apply data augmentation (train only)

        Returns:
            tf.data.Dataset instance

        Raises:
            ImportError: If TensorFlow is not installed
        """
        tf = _require_tensorflow()

        # Load data
        self.load_events(split)  # Load but don't store unused
        image_paths = [str(path) for path in self.get_image_paths(split)]
        labels = self.get_labels(split).values
        label_mapping = self.get_label_mapping(split)
        label_indices = [label_mapping[label] for label in labels]

        # Create dataset
        dataset = tf.data.Dataset.from_tensor_slices(
            (image_paths, label_indices)
        )

        # Shuffle if requested
        if shuffle:
            dataset = dataset.shuffle(buffer_size=len(image_paths))

        load_and_preprocess = _tf_preprocessor(
            tf, image_size, augment and split == "train", normalize
        )

        dataset = dataset.map(
            load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE
        )
        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset


# Module-level functions that load a dataset in one call


def load_dataset_info(dataset_dir: Union[str, Path]) -> DNNDatasetInfo:
    """
    Load dataset information from a DNNDatasets directory.

    Args:
        dataset_dir: Path to dataset directory

    Returns:
        DNNDatasetInfo object with dataset metadata

    Example:
        >>> info = load_dataset_info(
        ...     './dnndatasets/ds-digiface1m72_subset-0to2000'
        ... )
        >>> print(info.name)
        >>> print(info.available_splits)
    """
    return DNNDatasetInfo(dataset_dir)


def load_events(
    dataset_dir: Union[str, Path], split: Optional[str] = None
) -> pd.DataFrame:
    """
    Load events file for a specific split.

    This function returns a pandas DataFrame with the
    events data. It reads split-specific files (events_train.tsv)
    and the combined split 'all' (events_all.tsv or events.tsv).

    Args:
        dataset_dir: Path to dataset directory
        split: Dataset split ('train', 'val', 'test', 'all', etc.)
               None reads the combined split 'all'.

    Returns:
        DataFrame containing the events data

    Examples:
        >>> # Load split-specific file
        >>> train_events = load_events(
        ...     './dnndatasets/ds-digiface1m72_subset-0to2000', 'train'
        ... )
        >>> print(f"Total images: {len(train_events)}")
        >>> print(
        ...     f"Unique identities: "
        ...     f"{train_events['identifier'].nunique()}"
        ... )
        >>>
        >>> # Load the combined split
        >>> all_events = load_events(
        ...     './dnndatasets/ds-digiface1m72_subset-0to2000'
        ... )
        >>> # or explicitly
        >>> all_events = load_events(
        ...     './dnndatasets/ds-digiface1m72_subset-0to2000', 'all'
        ... )
        >>>
        >>> # Perform pandas operations on the returned DataFrame
        >>> events = load_events(
        ...     './dnndatasets/ds-digiface1m72_subset-0to2000', 'train'
        ... )
        >>> grouped = events.groupby('identifier').size()
        >>> print(f"Images per identity: {grouped.mean():.1f}")
    """
    loader = DNNDatasetLoader(dataset_dir)
    return loader.load_events(split)


def create_pytorch_dataloader(
    dataset_dir: Union[str, Path],
    split: str = "train",
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    transform: Optional[Callable] = None,
    **kwargs,
):
    """
    Create a PyTorch DataLoader with sensible defaults.

    Args:
        dataset_dir: Path to dataset directory
        split: Dataset split
        batch_size: Batch size
        shuffle: Whether to shuffle
        num_workers: Number of worker processes
        transform: Optional image transform
        **kwargs: Additional arguments for DataLoader

    Returns:
        PyTorch DataLoader instance

    Example:
        >>> from torchvision import transforms
        >>>
        >>> transform = transforms.Compose([
        ...     transforms.Resize(256),
        ...     transforms.CenterCrop(224),
        ...     transforms.ToTensor(),
        ...     transforms.Normalize(mean=[0.485, 0.456, 0.406],
        ...                        std=[0.229, 0.224, 0.225])
        ... ])
        >>>
        >>> loader = create_pytorch_dataloader(
        ...     './dnndatasets/ds-digiface1m72_subset-0to2000',
        ...     split='train',
        ...     batch_size=32,
        ...     transform=transform
        ... )
        >>>
        >>> for images, labels in loader:
        ...     # Train your model
        ...     pass
    """
    _require_torch()

    from torch.utils.data import DataLoader

    loader = DNNDatasetLoader(dataset_dir)
    dataset = loader.get_pytorch_dataset(split=split, transform=transform)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        **kwargs,
    )


def create_tensorflow_dataset(
    dataset_dir: Union[str, Path],
    split: str = "train",
    batch_size: int = 32,
    shuffle: bool = True,
    **kwargs,
):
    """
    Create a TensorFlow Dataset with sensible defaults.

    Args:
        dataset_dir: Path to dataset directory
        split: Dataset split
        batch_size: Batch size
        shuffle: Whether to shuffle
        **kwargs: Additional arguments for get_tensorflow_dataset

    Returns:
        tf.data.Dataset instance

    Example:
        >>> train_dataset = create_tensorflow_dataset(
        ...     './dnndatasets/ds-digiface1m72_subset-0to2000',
        ...     split='train',
        ...     batch_size=32,
        ...     image_size=(224, 224),
        ...     augment=True
        ... )
        >>>
        >>> for images, labels in train_dataset:
        ...     # Train your model
        ...     pass
    """
    loader = DNNDatasetLoader(dataset_dir)
    return loader.get_tensorflow_dataset(
        split=split, batch_size=batch_size, shuffle=shuffle, **kwargs
    )
