"""Flat public surface for :mod:`dnndatasets.diagnostics`."""

from dnndatasets.diagnostics.class_population import (
    compute_class_populations,
    compute_pool_populations,
)
from dnndatasets.diagnostics.filters import (
    filter_classes_by_population,
    filter_images_by_quality,
    match_datasets_by_property,
)
from dnndatasets.diagnostics.image_stats import (
    compute_image_stats,
    laplacian_variance,
)
from dnndatasets.diagnostics.plotting import (
    plot_channel_means_panel,
    plot_class_population_panel,
    plot_comparison,
    plot_file_size_panel,
    plot_raincloud_panel,
    plot_resolution_panel,
    plot_sharpness_panel,
    plot_stimulus_comparison,
    stimulus_features,
)
from dnndatasets.diagnostics.compare import (
    compare_stimulus_sets,
    describe_stimulus_set,
)
from dnndatasets.diagnostics.duplicates import (
    find_near_duplicates,
    identical_items,
    near_duplicates,
)
from dnndatasets.diagnostics.runner import (
    compare_datasets,
    run_diagnostics,
)
from dnndatasets.diagnostics.types import (
    DatasetComparison,
    DatasetDiagnostics,
    FilterResult,
)

__all__ = [
    "DatasetComparison",
    "DatasetDiagnostics",
    "FilterResult",
    "compare_datasets",
    "compare_stimulus_sets",
    "describe_stimulus_set",
    "find_near_duplicates",
    "identical_items",
    "near_duplicates",
    "compute_class_populations",
    "compute_image_stats",
    "compute_pool_populations",
    "filter_classes_by_population",
    "filter_images_by_quality",
    "laplacian_variance",
    "match_datasets_by_property",
    "plot_channel_means_panel",
    "plot_class_population_panel",
    "plot_comparison",
    "plot_file_size_panel",
    "plot_raincloud_panel",
    "plot_resolution_panel",
    "plot_sharpness_panel",
    "plot_stimulus_comparison",
    "stimulus_features",
    "run_diagnostics",
]
