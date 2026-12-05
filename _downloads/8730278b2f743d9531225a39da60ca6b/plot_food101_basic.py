"""
Food-101: category subset
=========================

This example downloads three Food-101 categories at five images each
and reads the written set back with the package's own readers. Start
here if you are new to dnndatasets: the set shows the three things
every stimulus set carries.

Food-101 ships 101 food categories at 1 000 images each. A prototype
usually needs a handful of categories and few enough images per
category to fit in a laptop's memory. You build such a slice with
:class:`~dnndatasets.Food101SubsetConfig` and
:class:`~dnndatasets.DownloadConfig`.

Every stimulus set has a directory named after its selection, a layout
shared by every dataset, and an events file listing every image.
Everything printed below comes from the files the downloader wrote.
"""

# %%
# Imports
# -------
# The downloader and its subset configuration build the set;
# :func:`~dnndatasets.dataset_tree`, :func:`~dnndatasets.load_dataset_info`
# and :func:`~dnndatasets.load_events` read it back.
import os
import tempfile
from pathlib import Path

from dnndatasets.api import dataset_tree, load_dataset_info, load_events
from dnndatasets.base import DownloadConfig
from dnndatasets.vision.food101 import Food101Downloader, Food101SubsetConfig

# %%
# Specify the slice
# -----------------
# Pizza, sushi and ice cream: three foods that look nothing alike. Five
# images each keeps the total under twenty, and the seed keeps the
# exact five reproducible across runs. ``split="train"`` reads only
# Food-101's published training split.
#
# Each run of this example downloads to a fresh directory. A download
# refuses a directory that already holds a dataset.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

# The gallery shows this run directory as ``<data>``.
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
# The slice comes from Food-101's Hugging Face mirror. The first run
# fetches the split's parquet files and caches them, and the fifteen
# images are extracted from those files. Later runs read the cache.
# The result names the set's directory and counts the images written.

result = Food101Downloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])

print(
    f"Downloaded {result['num_images']} images "
    f"across {result['num_categories']} categories"
)

# %%
# Written set
# -----------
# The directory name, ``ds-food101_split-train_cat-3_fpc-5``, encodes
# the selection: the split, the number of categories and the files per
# category. Inside, the images sit under ``stimuli/<split>/<category>/``,
# next to one events file per split, the citation files under
# ``sourcedata/``, ``dataset_description.json`` and ``checksums.tsv``.
# :func:`~dnndatasets.dataset_tree` draws the layout and summarizes
# crowded directories.

print(dataset_tree(dataset_dir))

# %%
# Events file
# -----------
# :func:`~dnndatasets.load_dataset_info` lists the set's splits, one per
# events file, and :func:`~dnndatasets.load_events` reads one as a
# DataFrame. Each row is one image: its category folder, numeric label
# and readable class name, its split, its position in the source split
# (``identifier``, repeated in ``source_ref``) and its file. Reading the
# events file is the quickest way to check the subset's contents.

info = load_dataset_info(dataset_dir)
print(f"Splits: {info.available_splits}")

events = load_events(dataset_dir, split="train")

print(f"\nEvents columns: {list(events.columns)}")
print(f"Rows: {len(events)}")

# %%
# Per-category counts
# -------------------
# ``files_per_category`` applies to each category, so the slice is
# balanced: every category below holds five images. ``class_name`` is
# the category with its underscores replaced, so ``ice_cream`` reads
# ``ice cream``.

counts = events["identity_folder"].value_counts().sort_index()
for category, count in counts.items():
    print(f"  {category}: {count} images")

print(f"\nDistinct categories: {events['identity_folder'].nunique()}")
print(f"Human-readable names: {sorted(events['class_name'].unique())}")
