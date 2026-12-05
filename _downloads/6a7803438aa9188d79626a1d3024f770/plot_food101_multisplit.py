"""
Food-101: both published splits in one download
===============================================

This example downloads Food-101's ``train`` and ``test`` splits in one
call and reads both back with one
:class:`~dnndatasets.api.DNNDatasetLoader`.

Food-101 publishes two splits. When you request both, they are written
side by side in one dataset directory, with the same layout, the same
events columns and the same labels. ``files_per_category`` applies to
each split.
"""

import os
import tempfile
from pathlib import Path

import pandas as pd

from dnndatasets.api import (
    DNNDatasetLoader,
    DownloadConfig,
    Food101Downloader,
    Food101SubsetConfig,
)

# %%
# Subset
# ------
# Pass the split names to ``splits``. It takes the names Food-101
# publishes, and any other name raises an error before a download
# starts. Five categories at three images per split give thirty
# images.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

data_dir = Path(
    tempfile.mkdtemp(prefix="food101-multisplit-", dir=example_root)
)

subset_config = Food101SubsetConfig(
    categories=[
        "steak",
        "grilled_salmon",
        "caesar_salad",
        "french_fries",
        "chocolate_cake",
    ],
    files_per_category=3,
    splits=["train", "test"],
    random_seed=42,
)

config = DownloadConfig(
    data_dir=data_dir,
    subset_config=subset_config,
    show_progress=False,
)

# %%
# Download
# --------
# One call reads both splits. The set's directory name joins them as
# ``split-train+test``, in the order you requested them.

result = Food101Downloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])

print(f"Set: {dataset_dir.name}")
print(
    f"Downloaded {result['num_images']} images "
    f"across {result['num_categories']} categories"
)

# %%
# Events files
# ------------
# The loader lists the set's splits from its events files, one
# ``events_<split>.tsv`` each, and reads each split by name. Both have
# the same columns. Each category holds three images in each split:
# the count is per split, not shared between them.

loader = DNNDatasetLoader(dataset_dir)
print(f"Splits: {loader.info.available_splits}")

for split in loader.info.available_splits:
    events = loader.load_events(split)
    print(f"\nevents_{split}.tsv: {len(events)} rows")
    print(f"  columns: {list(events.columns)}")
    counts = events["identity_folder"].value_counts().sort_index()
    for category, count in counts.items():
        print(f"  {category}: {count}")

# %%
# Label mapping
# -------------
# Both splits give each category the same label. The loader keeps each
# split it has read, and combining the two tables does not read the
# files again.

merged = pd.concat(
    loader.load_events(split) for split in loader.info.available_splits
)
mapping = merged[["identity_folder", "label", "class_name"]]
mapping = mapping.drop_duplicates()

print(f"\nCategories present in both splits: {len(mapping)}")
for _, row in mapping.sort_values("identity_folder").iterrows():
    print(
        f"  {row['identity_folder']} -> label {row['label']}, "
        f"{row['class_name']}"
    )
