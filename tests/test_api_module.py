"""Tests for the dnndatasets.api flat public surface."""

import importlib

import pytest

_EXPORTS = [
    pytest.param(
        "dnndatasets.api",
        (
            "BaseDatasetDownloader",
            "BaseDatasetInfo",
            "DatasetInfo",
            "DownloadConfig",
            "SubsetConfig",
            "create_dataset_downloader",
            "get_all_dataset_info",
            "get_dataset_info",
            "list_available_datasets",
            "register_dataset",
            "download_file_with_progress",
            "extract_archive",
            "format_bytes",
            "get_download_cache_dir",
            "verify_file_integrity",
            "DNNDatasetInfo",
            "DNNDatasetLoader",
            "load_dataset_info",
            "load_events",
            "dataset_tree",
            "plot_stimulus_comparison",
            "DatasetDiagnostics",
            "DatasetComparison",
            "FilterResult",
            "run_diagnostics",
            "compare_datasets",
            "filter_classes_by_population",
            "filter_images_by_quality",
            "match_datasets_by_property",
            "plot_comparison",
        ),
        id="api",
    ),
    pytest.param(
        "dnndatasets.vision.api",
        (
            "DigiFace1M5Downloader",
            "DigiFace1M72Downloader",
            "Food101Downloader",
            "ImageNet1KDownloader",
            "EcosetDownloader",
            "EcosetSubsetConfig",
        ),
        id="vision",
    ),
    pytest.param(
        "dnndatasets.audition.api",
        (
            "Esc50Downloader",
            "Esc50SubsetConfig",
            "Fsd50kDownloader",
            "Fsd50kSubsetConfig",
            "NaturalSounds165Downloader",
            "NaturalSounds165SubsetConfig",
            "VggsoundDownloader",
            "VggsoundSubsetConfig",
        ),
        id="audition",
    ),
    pytest.param(
        "dnndatasets.citations.api",
        (
            "generate_boilerplate_from_download",
            "generate_dataset_boilerplate",
            "save_citation_boilerplate_on_download",
        ),
        id="citations",
    ),
    pytest.param(
        "dnndatasets.diagnostics.api",
        (
            "DatasetDiagnostics",
            "DatasetComparison",
            "FilterResult",
            "compute_image_stats",
            "laplacian_variance",
            "compute_class_populations",
            "compute_pool_populations",
            "run_diagnostics",
            "compare_datasets",
            "filter_classes_by_population",
            "filter_images_by_quality",
            "match_datasets_by_property",
            "plot_comparison",
        ),
        id="diagnostics",
    ),
]


@pytest.mark.parametrize("module_name, names", _EXPORTS)
def test_a_public_surface_exports_its_names(module_name, names):
    """Every name in a public surface's ``__all__`` resolves to an
    attribute, and the surface lists each of its names in ``__all__``
    and resolves each to a callable class or function."""
    api = importlib.import_module(module_name)

    for name in api.__all__:
        assert hasattr(api, name), f"{module_name} missing: {name}"
    for name in names:
        assert name in api.__all__, f"{module_name}.__all__ missing: {name}"
        assert callable(getattr(api, name)), f"{module_name}.{name}"


@pytest.mark.parametrize(
    "submodule_name", ["dnndatasets.audition.api", "dnndatasets.vision.api"]
)
def test_api_exports_every_shipped_downloader(submodule_name):
    """Every name public in a modality's API is in dnndatasets.api.

    dnndatasets.api offers external code its stable names in one place,
    so a name that a modality's API declares public has to be there
    too, as the same object.
    """
    import dnndatasets.api as api

    submodule = importlib.import_module(submodule_name)
    missing = [name for name in submodule.__all__ if name not in api.__all__]

    assert not missing, (
        f"public in {submodule_name} but absent from "
        f"dnndatasets.api: {missing}"
    )
    for name in submodule.__all__:
        assert getattr(api, name) is getattr(submodule, name)
