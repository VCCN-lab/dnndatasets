"""
Food-101: imbalanced and balanced category pools
================================================

This example builds a skewed pool of Food-101 categories and a balanced
control, then measures the skew from the events files. Use it when you
want to test how a classifier copes with uneven class counts.

Food-101 itself is balanced: every category holds 750 training and
250 test images. Food photographed in the wild is not, since some
dishes are photographed far more often than others. A classifier
trained on such a skew falls back on the majority class whenever it is
uncertain. Training on a skewed pool and comparing it with a balanced
control shows this early.

The last section prints the imbalance ratio of each pool, read from its
events files with :func:`~dnndatasets.load_events`. A balanced pool
sits at 1.0, and the ratio grows the more one category dominates.
"""

# %%
# Imports
# -------
import os
import tempfile
from pathlib import Path

import pandas as pd

from dnndatasets.api import load_events
from dnndatasets.base import DownloadConfig
from dnndatasets.vision.food101 import Food101Downloader, Food101SubsetConfig

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

# %%
# Build the skewed pool
# ---------------------
# ``files_per_category`` sets one count for every category in a
# download, so the skewed pool takes two downloads: pizza and sushi at
# five images each, hamburger at two. Both come from the training
# split, each in a directory of its own. The counts are small; this
# example measures the ratio between them.

majority_config = DownloadConfig(
    data_dir=Path(
        tempfile.mkdtemp(prefix="food101-pool-", dir=example_root)
    ),
    subset_config=Food101SubsetConfig(
        categories=["pizza", "sushi"],
        files_per_category=5,
        split="train",
        random_seed=42,
    ),
    show_progress=False,
)
majority = Food101Downloader(config=majority_config).download()

minority_config = DownloadConfig(
    data_dir=Path(
        tempfile.mkdtemp(prefix="food101-pool-", dir=example_root)
    ),
    subset_config=Food101SubsetConfig(
        categories=["hamburger"],
        files_per_category=2,
        split="train",
        random_seed=42,
    ),
    show_progress=False,
)
minority = Food101Downloader(config=minority_config).download()

# Combine the two events tables, as a training loop would.
skewed = pd.concat(
    [
        load_events(majority["dataset_dir"], split="train"),
        load_events(minority["dataset_dir"], split="train"),
    ]
)

# %%
# Build the balanced control
# --------------------------
# The same three categories, five images each.

balanced_config = DownloadConfig(
    data_dir=Path(
        tempfile.mkdtemp(prefix="food101-pool-", dir=example_root)
    ),
    subset_config=Food101SubsetConfig(
        categories=["pizza", "sushi", "hamburger"],
        files_per_category=5,
        split="train",
        random_seed=42,
    ),
    show_progress=False,
)
balanced_result = Food101Downloader(config=balanced_config).download()
balanced = load_events(balanced_result["dataset_dir"], split="train")

# %%
# Measure the skew
# ----------------
# The imbalance ratio is the largest category count divided by the
# smallest. The skewed pool sits at 2.5: five images of each majority
# category for every two of the minority one.

ratios = {}
for name, events in (("Skewed", skewed), ("Balanced", balanced)):
    counts = events["class_name"].value_counts().sort_index()
    ratios[name] = counts.max() / counts.min()
    print(f"\n{name}: {len(events)} images")
    for category, count in counts.items():
        print(f"  {category}: {count}")
    print(f"  imbalance ratio: {ratios[name]:.2f}")

print(
    f"\nThe skewed pool shows the majority class "
    f"{ratios['Skewed']:.1f} times as often as the minority one; "
    f"the control sits at {ratios['Balanced']:.1f}."
)
