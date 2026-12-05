"""
Diagnostics: two-dataset comparison
===================================

This example compares two small Food-101 sets, savory dishes and
desserts, on their image properties and class counts.

When you train or evaluate on two image datasets side by side, a
difference in resolution, file size, color, sharpness or class balance
can matter more than either dataset on its own. You run the
pixel-level and per-class diagnostics on each set, plot them side by
side, and pass one summary to a quality filter.
"""

import os
import json
import tempfile
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from dnndatasets.api import (  # noqa: E402
    DatasetComparison,
    DNNDatasetLoader,
    DownloadConfig,
    Food101Downloader,
    Food101SubsetConfig,
    filter_images_by_quality,
    plot_comparison,
    run_diagnostics,
)

# %%
# Two sets
# --------
# Each set holds three Food-101 categories with five images each, in a
# directory of its own. Food-101 is read in bulk by default: the first
# run downloads the split's parquet files from the Hugging Face Hub and
# caches them, and the selected images are read from them.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

# In the output below, ``<data>`` stands for this directory.
data_root = Path(
    tempfile.mkdtemp(prefix="diagnostics-", dir=example_root)
)

# Two slices of Food-101: savory dishes against desserts.
savory_config = DownloadConfig(
    data_dir=data_root / "savory",
    subset_config=Food101SubsetConfig(
        categories=["pizza", "hamburger", "french_fries"],
        files_per_category=5,
        split="train",
        random_seed=42,
    ),
    show_progress=False,
)

dessert_config = DownloadConfig(
    data_dir=data_root / "dessert",
    subset_config=Food101SubsetConfig(
        categories=["tiramisu", "cheesecake", "ice_cream"],
        files_per_category=5,
        split="test",
        random_seed=42,
    ),
    show_progress=False,
)

# Some Food-101 JPEGs have truncated EXIF data; silence PIL's warning
# about it during the downloads.
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", "Truncated File Read")
    savory_result = Food101Downloader(config=savory_config).download()
    dessert_result = Food101Downloader(config=dessert_config).download()

savory_path = savory_result["dataset_dir"]
dessert_path = dessert_result["dataset_dir"]

# %%
# Diagnostics per set
# -------------------
# :func:`~dnndatasets.api.run_diagnostics` summarizes one set as a JSON-safe
# dict that you can log next to a training run. The two sets come from
# different Food-101 splits, so you pass the split of each set.
#
# Each summary holds the number of images and classes, the mean and
# range of the image resolution, the file size in KB, the mean of each
# color channel on the 0 to 255 scale, the sharpness, and the smallest,
# largest and mean number of images per class. Sharpness is the
# variance of the Laplacian of the image, averaged over its color
# channels; higher values mean sharper images.

savory_loader = DNNDatasetLoader(savory_path)
dessert_loader = DNNDatasetLoader(dessert_path)

per_source = [
    ("savory", savory_loader, "train"),
    ("desserts", dessert_loader, "test"),
]

diagnostics = {}
for name, loader, split in per_source:
    diag = run_diagnostics(loader, name=name, split=split)
    diagnostics[name] = diag
    print(f"=== {name} ===")
    print(json.dumps(diag.summary(), indent=2))

# %%
# Comparison object
# -----------------
# The plotting function takes a :class:`~dnndatasets.api.DatasetComparison`
# that holds both :class:`~dnndatasets.api.DatasetDiagnostics` objects.
# :func:`~dnndatasets.api.compare_datasets` returns the same object when
# every source shares one split.

comparison = DatasetComparison(diagnostics=diagnostics)

# %%
# Comparison plot
# ---------------
# :func:`~dnndatasets.api.plot_comparison` draws four panels on a 2×2 grid:
# resolution, file size, per-channel intensity and sharpness, in the
# Okabe-Ito colorblind-safe palette with one legend for the figure.
# Where one dataset's boxes sit far above the other's, or the clusters
# do not overlap, the two datasets are not interchangeable for your
# task, and you may want to compensate before training.

fig = plot_comparison(comparison, figsize=(11, 9))
plt.show()

# %%
# Quality filter
# --------------
# :func:`~dnndatasets.api.filter_images_by_quality` takes the diagnostics
# of one set. Here it drops every savory image under 96×96 pixels or in
# the bottom quartile of sharpness. The returned
# :class:`~dnndatasets.api.FilterResult` holds the paths that pass and the
# number of images dropped for each reason. The images stay on disk;
# the result tells you which ones to use.
#
# A sharpness percentile is relative to the set, so it drops part of
# any set whose images vary in sharpness.

savory_diag = comparison.diagnostics["savory"]
result = filter_images_by_quality(
    savory_diag,
    min_resolution=(96, 96),
    min_sharpness_percentile=25.0,
)
print("filter_images_by_quality result:")
print(f"  kept:    {result.kept_mask.sum()} / {savory_diag.n_images}")
print(f"  dropped: {result.dropped_summary}")
