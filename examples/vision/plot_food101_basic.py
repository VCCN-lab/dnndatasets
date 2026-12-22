"""
Food-101: category subset
=========================

This example downloads five images each of three Food-101 categories
and reads the set back. If you are new to dnndatasets, start here.

Food-101 has 101 food categories with 1,000 images each. You choose
categories and the number of images per category with
:class:`~dnndatasets.api.Food101SubsetConfig`, and hand it to the
downloader in a :class:`~dnndatasets.api.DownloadConfig`.
"""

import os
import tempfile
from pathlib import Path

from dnndatasets.api import (
    DownloadConfig,
    Food101Downloader,
    Food101SubsetConfig,
    dataset_tree,
    load_dataset_info,
    load_events,
)

# %%
# Subset
# ------
# Name the categories and the number of images per category.
# ``split="train"`` reads from Food-101's training split, and
# ``random_seed`` fixes which five images you get.
#
# A download stops if its directory already holds a dataset, so each
# run of this example writes to a new directory.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

# In the output below, ``<data>`` stands for this directory.
data_dir = Path(
    tempfile.mkdtemp(prefix="food101-basic-", dir=example_root)
)

subset_config = Food101SubsetConfig(
    categories=["pizza", "sushi", "ice_cream"],
    files_per_category=5,
    split="train",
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
# The images come from Food-101's copy on the Hugging Face Hub. The
# first run downloads the training split's parquet files and caches
# them; later runs read the cache. The result holds the set's directory
# and the number of images written.

result = Food101Downloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])

print(
    f"Downloaded {result['num_images']} images "
    f"across {result['num_categories']} categories"
)

# %%
# Set layout
# ----------
# The directory name,
# ``ds-food101_split-train_cat-3_fpc-5_seed-42_id-<id>``, records the
# split, the number of categories, the images per category and the
# seed, and ends with an id of the request.
# :func:`~dnndatasets.api.dataset_tree` prints the layout every dataset
# shares: the images under ``stimuli/<split>/<category>/``, one events
# file per split, the citation files under ``sourcedata/``,
# ``dataset_description.json`` and ``checksums.tsv``.

print(dataset_tree(dataset_dir))

# %%
# Events file
# -----------
# :func:`~dnndatasets.api.load_dataset_info` lists the set's splits, and
# :func:`~dnndatasets.api.load_events` reads the events file of one split as
# a DataFrame. Each row describes one image: its category folder, label
# and class name, its split, its position in the source split
# (``identifier``, repeated in ``source_ref``) and its file.

info = load_dataset_info(dataset_dir)
print(f"Splits: {info.available_splits}")

events = load_events(dataset_dir, split="train")

print(f"\nEvents columns: {list(events.columns)}")
print(f"Rows: {len(events)}")

# %%
# Images per category
# -------------------
# ``files_per_category`` applies to every category, so each one holds
# five images. ``category`` spells the category with spaces:
# ``ice_cream`` becomes ``ice cream``.

counts = events["identity_folder"].value_counts().sort_index()
for category, count in counts.items():
    print(f"  {category}: {count} images")

print(f"\nDistinct categories: {events['identity_folder'].nunique()}")
print(f"Human-readable names: {sorted(events['category'].unique())}")
