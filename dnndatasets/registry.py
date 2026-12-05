"""
Dataset registry for managing available datasets.

This module provides a registry system for discovering and managing
dataset downloaders.
"""

from typing import Dict, Type, List, Union
from dataclasses import fields

from .base import (
    BaseDatasetDownloader,
    BaseDatasetInfo,
    DatasetInfo,
    SubsetConfig,
)


class UnknownDatasetError(KeyError, ValueError):
    """Raised for a dataset name no downloader is registered under."""

    def __str__(self) -> str:
        """Return the message without the quotes ``KeyError`` adds."""
        return str(self.args[0])


class DatasetRegistry:
    """Registry for dataset downloaders and metadata.

    This class maintains a central registry of all available dataset
    downloaders, allowing dynamic discovery and instantiation of
    dataset classes. It provides methods to register new datasets,
    retrieve downloader classes, and query dataset information.

    Attributes
    ----------
    _datasets : dict
        Internal mapping from dataset names to downloader classes.

    Examples
    --------
    Register and use a dataset:

    >>> registry = DatasetRegistry()
    >>> registry.register('imagenet1k', ImageNet1KDownloader)
    >>>
    >>> # List available datasets
    >>> print(registry.list_datasets())
    ['imagenet1k', 'food101', 'digiface1m72']
    >>>
    >>> # Get downloader class
    >>> downloader_class = registry.get_downloader('imagenet1k')
    >>> downloader = downloader_class(config)
    >>>
    >>> # Get dataset info
    >>> info = registry.get_dataset_info('imagenet1k')
    >>> print(info.description)
    """

    def __init__(self):
        """Initialize an empty dataset registry."""
        self._datasets: Dict[
            str, Type[Union[BaseDatasetDownloader, BaseDatasetInfo]]
        ] = {}

    def register(
        self,
        name: str,
        downloader_class: Type[Union[BaseDatasetDownloader, BaseDatasetInfo]],
    ):
        """
        Register a dataset downloader class in the registry.

        This method adds a dataset downloader to the registry, making it
        available for use throughout the application. The downloader can
        then be retrieved by name using get_downloader() or instantiated
        via create_dataset_downloader().

        Parameters
        ----------
        name : str
            Unique identifier for the dataset (e.g., 'imagenet1k',
            'food101'). This name will be used to retrieve the downloader
            later.
        downloader_class : Type[BaseDatasetDownloader] or
                           Type[BaseDatasetInfo]
            The downloader class to register. Must inherit from either
            BaseDatasetDownloader or BaseDatasetInfo.

        Raises
        ------
        ValueError
            If downloader_class doesn't inherit from BaseDatasetDownloader
            or BaseDatasetInfo.

        Examples
        --------
        >>> registry = DatasetRegistry()
        >>> registry.register('imagenet1k', ImageNet1KDownloader)
        >>> registry.register('custom_dataset', MyCustomDownloader)
        """
        # Validate that class inherits from base classes
        # Accept both old BaseDatasetDownloader and new BaseDatasetInfo
        if not (
            issubclass(downloader_class, BaseDatasetDownloader)
            or issubclass(downloader_class, BaseDatasetInfo)
        ):
            raise ValueError(
                "Downloader class must inherit from "
                "BaseDatasetDownloader or BaseDatasetInfo"
            )

        # Add to registry
        self._datasets[name] = downloader_class

    def get_downloader(
        self, name: str
    ) -> Type[Union[BaseDatasetDownloader, BaseDatasetInfo]]:
        """
        Retrieve a dataset downloader class by its registered name.

        This method looks up a previously registered downloader class.
        The returned class can then be instantiated with a DownloadConfig.

        Parameters
        ----------
        name : str
            The registered name of the dataset.

        Returns
        -------
        Type[BaseDatasetDownloader] or Type[BaseDatasetInfo]
            The downloader class registered under ``name``.

        Raises
        ------
        UnknownDatasetError
            If no downloader is registered under ``name``.

        Examples
        --------
        >>> registry = DatasetRegistry()
        >>> downloader_class = registry.get_downloader('imagenet1k')
        >>> config = DownloadConfig(data_dir='./data')
        >>> downloader = downloader_class(config)
        >>> downloader.download()
        """
        if name not in self._datasets:
            raise UnknownDatasetError(
                f"{name!r} is not a registered dataset. Registered: "
                f"{sorted(self._datasets)}."
            )
        return self._datasets[name]

    def list_datasets(self) -> List[str]:
        """
        Get a list of all registered dataset names.

        Returns
        -------
        List[str]
            List of dataset identifiers that have been registered.

        Examples
        --------
        >>> registry = DatasetRegistry()
        >>> datasets = registry.list_datasets()
        >>> print(f"Available datasets: {', '.join(datasets)}")
        Available datasets: imagenet1k, food101, digiface1m72
        """
        return list(self._datasets.keys())

    def get_dataset_info(self, name: str) -> DatasetInfo:
        """
        Retrieve metadata for a registered dataset.

        This method instantiates the downloader (with default config) to
        access its DatasetInfo. Useful for querying dataset properties
        without downloading.

        Parameters
        ----------
        name : str
            The registered name of the dataset.

        Returns
        -------
        DatasetInfo
            Dataset metadata.

        Raises
        ------
        UnknownDatasetError
            If no downloader is registered under ``name``.

        Examples
        --------
        >>> registry = DatasetRegistry()
        >>> info = registry.get_dataset_info('imagenet1k')
        >>> print(f"Dataset: {info.name}")
        >>> print(f"Size: {info.size_gb} GB")
        >>> print(f"Classes: {info.num_classes}")
        Dataset: imagenet1k
        Size: 144.0 GB
        Classes: 1000
        """
        downloader_class = self.get_downloader(name)

        # Instantiate with default config to access info property.
        # A registered downloader that cannot be instantiated raises.
        return downloader_class().info

    def get_all_dataset_info(self) -> Dict[str, DatasetInfo]:
        """Get information for all registered datasets."""
        info_dict = {}
        # Iterate through all registered datasets
        for name in self.list_datasets():
            info_dict[name] = self.get_dataset_info(name)
        return info_dict

    def create_downloader(self, name: str, **kwargs) -> BaseDatasetDownloader:
        """
        Create a dataset downloader instance.

        Args:
            name: Dataset name.
            **kwargs: Arguments to pass to downloader constructor.

        Returns:
            Downloader instance.

        Raises:
            UnknownDatasetError: If no downloader is registered under
                ``name``.
        """
        return self.get_downloader(name)(**kwargs)


# Global registry instance
_global_registry = DatasetRegistry()


def register_dataset(name: str, downloader_class: Type[BaseDatasetDownloader]):
    """
    Register a dataset downloader in the global registry.

    This is the main entry point for making custom datasets available
    throughout the application. Once registered, datasets can be
    instantiated using create_dataset_downloader().

    Parameters
    ----------
    name : str
        Unique identifier for the dataset.
    downloader_class : Type[BaseDatasetDownloader]
        The downloader class implementing dataset download logic.

    Examples
    --------
    >>> class MyDataset(BaseDatasetDownloader):
    ...     @property
    ...     def info(self):
    ...         return DatasetInfo(name='mydataset', description='...')
    ...     def download(self):
    ...         # Implementation
    ...         pass
    >>>
    >>> register_dataset('mydataset', MyDataset)
    """
    _global_registry.register(name, downloader_class)


def get_dataset_downloader(name: str) -> Type[BaseDatasetDownloader]:
    """Get a dataset downloader class from the global registry.

    Raises
    ------
    UnknownDatasetError
        If no downloader is registered under ``name``.
    """
    return _global_registry.get_downloader(name)


def list_available_datasets() -> List[str]:
    """
    Get a list of all registered dataset names.

    Returns
    -------
    List[str]
        List of dataset identifiers available for download.

    Examples
    --------
    >>> datasets = list_available_datasets()
    >>> print(f"Available: {', '.join(datasets)}")
    Available: imagenet1k, food101, digiface1m72
    """
    return _global_registry.list_datasets()


def get_dataset_info(name: str) -> DatasetInfo:
    """
    Retrieve metadata for a specific dataset.

    Parameters
    ----------
    name : str
        Name of the registered dataset.

    Returns
    -------
    DatasetInfo
        Dataset metadata.

    Raises
    ------
    UnknownDatasetError
        If no downloader is registered under ``name``.

    Examples
    --------
    >>> info = get_dataset_info('imagenet1k')
    >>> print(f"{info.name}: {info.num_classes} classes, {info.size_gb} GB")
    imagenet1k: 1000 classes, 144.0 GB
    """
    return _global_registry.get_dataset_info(name)


def get_all_dataset_info() -> Dict[str, DatasetInfo]:
    """
    Retrieve metadata for all registered datasets.

    Returns
    -------
    Dict[str, DatasetInfo]
        Dictionary mapping dataset names to their DatasetInfo objects.

    Examples
    --------
    >>> all_info = get_all_dataset_info()
    >>> for name, info in all_info.items():
    ...     print(f"{name}: {info.num_classes} classes")
    imagenet1k: 1000 classes
    food101: 101 classes
    digiface1m72: 10000 classes
    """
    return _global_registry.get_all_dataset_info()


def create_dataset_downloader(name: str, **kwargs) -> BaseDatasetDownloader:
    """Instantiate the downloader registered under ``name``.

    Parameters
    ----------
    name : str
        Name of the registered dataset (e.g., 'imagenet1k', 'food101').
    **kwargs
        Configuration parameters passed to the downloader. Common options:

        - config : DownloadConfig
            Pre-configured DownloadConfig object
        - data_dir : str or Path
            Directory for storing downloaded data
        - subset_config : SubsetConfig
            Configuration for dataset subsetting
        - verify_integrity : bool
            Whether to verify file checksums

    Returns
    -------
    BaseDatasetDownloader
        Configured downloader instance.

    Raises
    ------
    UnknownDatasetError
        If no downloader is registered under ``name``.

    Examples
    --------
    Basic usage with default configuration:

    >>> from dnndatasets.builtin import register_builtin_datasets
    >>> register_builtin_datasets()
    >>> downloader = create_dataset_downloader('imagenet1k')
    >>> result = downloader.download()

    With custom configuration:

    >>> from dnndatasets.api import DownloadConfig, ImageNet1KSubsetConfig
    >>> config = DownloadConfig(
    ...     subset_config=ImageNet1KSubsetConfig(num_categories=100)
    ... )
    >>> downloader = create_dataset_downloader('imagenet1k', config=config)
    >>> dataset_path = downloader.download()

    Using keyword arguments:

    >>> from dnndatasets.api import Food101SubsetConfig
    >>> downloader = create_dataset_downloader(
    ...     'food101', data_dir='./datasets',
    ...     subset_config=Food101SubsetConfig(
    ...         num_categories=50, files_per_category=100, random_seed=42
    ...     )
    ... )
    """
    return _global_registry.create_downloader(name, **kwargs)


def print_available_datasets():
    """
    Print a formatted table of all available datasets and their metadata.

    This function provides a human-readable overview of registered
    datasets, including their descriptions, sizes, sample counts, and
    other key properties.

    Examples
    --------
    >>> print_available_datasets()
    Available Datasets (3):
    ==================================================

    📊 imagenet1k
       Description: Large-scale image classification dataset
       Size: ~144.0 GB
       Samples: 1,281,167
       Classes: 1000
       Tasks: classification
       Homepage: https://www.image-net.org/

    📊 food101
       Description: Food classification with 101 categories
       Size: ~5.0 GB
       Samples: 101,000
       Classes: 101
    """
    datasets = get_all_dataset_info()

    if not datasets:
        print("No datasets registered.")
        return

    print(f"Available Datasets ({len(datasets)}):")
    print("=" * 50)

    for name, info in datasets.items():
        print(f"\n📊 {info.name}")
        print(f"   Description: {info.description}")
        if info.size_gb:
            print(f"   Size: ~{info.size_gb:.1f} GB")
        if info.num_samples:
            print(f"   Samples: {info.num_samples:,}")
        if info.num_classes:
            print(f"   Classes: {info.num_classes}")
        if info.tasks:
            print(f"   Tasks: {', '.join(info.tasks)}")
        if info.homepage:
            print(f"   Homepage: {info.homepage}")


def subset_config_class(name: str) -> Type[SubsetConfig]:
    """Return the subset configuration class a dataset reads.

    A dataset's own configuration declares the fields that dataset
    selects by, such as ImageNet-1K's hierarchy query. The generic
    :class:`~dnndatasets.base.SubsetConfig` declares none of them, and
    is returned for a dataset that declares no class of its own.

    Parameters
    ----------
    name : str
        The name a dataset is registered under.

    Returns
    -------
    type
        A :class:`~dnndatasets.base.SubsetConfig` subclass.

    Raises
    ------
    UnknownDatasetError
        If no dataset is registered under ``name``; it is also a
        ``ValueError``.

    Examples
    --------
    >>> from dnndatasets.builtin import register_builtin_datasets
    >>> register_builtin_datasets()
    >>> subset_config_class('imagenet1k').__name__
    'ImageNet1KSubsetConfig'
    """
    downloader = _global_registry.get_downloader(name)
    return getattr(downloader, "subset_config_class", SubsetConfig)


def build_subset_config(name: str, parameters: Dict) -> SubsetConfig:
    """Build a dataset's subset configuration from a mapping.

    Parameters
    ----------
    name : str
        The name a dataset is registered under.
    parameters : dict
        Field names and values for that dataset's configuration.

    Returns
    -------
    SubsetConfig
        An instance of the class
        :func:`~dnndatasets.api.subset_config_class` returns.

    Raises
    ------
    ValueError
        If no dataset is registered under ``name``, or if
        ``parameters`` names a field the configuration does not
        declare.

    Examples
    --------
    >>> from dnndatasets.builtin import register_builtin_datasets
    >>> register_builtin_datasets()
    >>> config = build_subset_config(
    ...     'imagenet1k', {'parent_category': 'artifact'}
    ... )
    >>> config.parent_category
    'artifact'
    """
    config_class = subset_config_class(name)
    declared = {field.name for field in fields(config_class)}
    unknown = sorted(set(parameters) - declared)
    if unknown:
        raise ValueError(
            f"{name!r} declares no parameter named "
            f"{', '.join(repr(one) for one in unknown)}. "
            f"{config_class.__name__} declares {sorted(declared)}."
        )
    return config_class(**dict(parameters))
