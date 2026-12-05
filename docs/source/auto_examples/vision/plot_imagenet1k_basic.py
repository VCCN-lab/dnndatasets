"""
ImageNet-1K: categories by WordNet ID
=====================================

This example streams three validation images each of three
ImageNet-1K categories, chosen by WordNet synset ID, and reads the set
back. Use it when you need a few specific categories, not the full
150 GB benchmark of 1,000 categories.

You name the categories by synset ID in ``categories``, and
:func:`~dnndatasets.api.load_events` reads the events file of the written
set.

.. note::

   The mirror is gated. Accept its conditions on
   https://huggingface.co/datasets/ILSVRC/imagenet-1k and make a token
   available, for example as the ``HF_TOKEN`` environment variable.
"""

import os
import tempfile
from pathlib import Path

from dnndatasets.api import (
    DownloadConfig,
    ImageNet1KDownloader,
    ImageNet1KSubsetConfig,
    load_dataset_info,
    load_events,
)

# %%
# Subset
# ------
# Name three WordNet synsets (a fish, a dog breed and a piece of
# equipment) and three images each from the validation split. With
# ``streaming=True`` the split is read row by row, and reading stops
# once every category holds its three images. Only part of the 50,000
# validation images is transferred. A stream keeps the images in the
# order the source lists them, and the seed does not choose them.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

data_dir = Path(
    tempfile.mkdtemp(prefix="imagenet1k-basic-", dir=example_root)
)

subset_config = ImageNet1KSubsetConfig(
    categories=["n01440764", "n02102040", "n02979186"],
    files_per_category=3,
    splits=["validation"],
    streaming=True,
    random_seed=42,
)

# verbose=False hides the stream's report of every hundred rows.
config = DownloadConfig(
    data_dir=data_dir,
    subset_config=subset_config,
    show_progress=False,
    verbose=False,
)

# %%
# Download
# --------
# The directory name records the split, the number of categories and
# the images per category, and ends in ``_stream`` for a streamed read.

result = ImageNet1KDownloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])

print(f"Set: {dataset_dir.name}")
print(
    f"Downloaded {result['num_images']} images "
    f"across {result['num_categories']} categories"
)
print(f"Categories: {result['categories']}")

# %%
# Events file
# -----------
# The events file of each split lists every image with its synset, its
# published class name and its place in the source: ``source_ref``
# reads ``validation:<position>``. The source is a git repository on
# the Hugging Face Hub, and the set records the commit the download
# read. You can trace a position back at that commit.

info = load_dataset_info(dataset_dir)
print(f"Splits: {info.available_splits}")
print(f"Source revision: {info.metadata['SourceVersion']['Revision']}")

events = load_events(dataset_dir, split="validation")

print(f"Events columns: {list(events.columns)}")
print(f"Rows: {len(events)}")

# %%
# Images per category
# -------------------
# ``files_per_category`` applies to every category, so each one holds
# three images. ``class_name`` is the class name ImageNet publishes,
# synonyms included.

counts = events.groupby(["synset_id", "class_name"]).size()
for (synset, name), count in counts.items():
    print(f"  {synset} {name}: {count} images")
