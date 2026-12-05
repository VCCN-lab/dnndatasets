"""
Food-101: both published splits in one download
===============================================

This example downloads Food-101's ``train`` and ``test`` splits in one
call and reads both back with one loader. Use it when your training
loop needs both splits in the same layout, so that swapping one for
the other changes nothing but the file being read.

Food-101 publishes exactly two splits. Asking for both writes them
side by side under a single dataset directory, with the same directory
structure, the same events columns and the same label mapping.

You download five categories at three images per split, list the
splits the set holds, and read both events files with one
:class:`~dnndatasets.DNNDatasetLoader`. The output shows that
``files_per_category`` applies to each split, and that the two splits
agree on every category's label.
"""

# %%
# Imports
# -------
import os
import tempfile
from pathlib import Path

import pandas as pd

from dnndatasets.api import DNNDatasetLoader
from dnndatasets.base import DownloadConfig
from dnndatasets.vision.food101 import Food101Downloader, Food101SubsetConfig

# %%
# Request both splits
# -------------------
# ``splits`` takes the names Food-101 publishes. Any other name is
# refused here, before a download starts.
#
# Five categories at three images each, per split, is thirty images in
# total, small enough to run while the documentation builds.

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
# Both splits are read in one call. The set's directory name joins
# them as ``split-train+test``, in the order you requested them.

result = Food101Downloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])

print(f"Set: {dataset_dir.name}")
print(
    f"Downloaded {result['num_images']} images "
    f"across {result['num_categories']} categories"
)

# %%
# One events file per split
# -------------------------
# A loader lists the set's splits from its events files, one
# ``events_<split>.tsv`` each, and reads each split by name. The two
# have the same columns, so a training loop written for one reads the
# other unchanged. Each category holds three images in each split: the
# count is per split, not shared between them.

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
# Shared label mapping
# --------------------
# Both splits index the same categories with the same labels, so a
# model trained on one split and evaluated on the other agrees with
# itself on the meaning of label 3. The loader holds each split it has
# read, so the two tables are combined without reading the files again.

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
