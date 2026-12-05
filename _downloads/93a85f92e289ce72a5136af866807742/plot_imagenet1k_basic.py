"""
ImageNet-1K: categories by WordNet ID
=====================================

This example selects three ImageNet-1K categories by WordNet synset
ID, streams three validation images of each from the Hugging Face
mirror, and reads the written set back. Use it when you need a handful
of specific categories and a few images per category, not the full
150 GB benchmark of 1 000 categories.

Everything printed below comes from the set itself, read with
:func:`~dnndatasets.load_events`. The output names the set's
directory, the columns every ImageNet-1K events file carries, and the
number of images per category.

.. note::

   The mirror is gated. Accept its conditions on
   https://huggingface.co/datasets/ILSVRC/imagenet-1k and make a token
   available, for example as the ``HF_TOKEN`` environment variable.
"""

# %%
# Imports
# -------
import os
import tempfile
from pathlib import Path

from dnndatasets.api import load_dataset_info, load_events
from dnndatasets.base import DownloadConfig
from dnndatasets.vision.imagenet1k import (
    ImageNet1KDownloader,
    ImageNet1KSubsetConfig,
)

# %%
# Specify the slice
# -----------------
# Three WordNet synsets (a fish, a dog breed, a piece of equipment) and
# three images each from the validation split. With ``streaming=True``
# the split is read row by row, and reading stops once every category
# holds its three images. Only part of the 50 000 validation images is
# transferred. A stream keeps the images in the order the source lists
# them, so the seed does not choose them.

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
# The directory name records the split, the number of categories, the
# files per category and the streamed read, as ``_stream`` at its end.

result = ImageNet1KDownloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])

print(f"Set: {dataset_dir.name}")
print(
    f"Downloaded {result['num_images']} images "
    f"across {result['num_categories']} categories"
)
print(f"Categories: {result['categories']}")

# %%
# Written set
# -----------
# One events file per split lists every image with its synset, its
# published class name and its place in the source: ``source_ref``
# reads ``validation:<position>``. The source is a git repository on
# the Hugging Face Hub. The set's record names the commit the download
# read, so you can trace a position back at that commit.

info = load_dataset_info(dataset_dir)
print(f"Splits: {info.available_splits}")
print(f"Source revision: {info.metadata['SourceVersion']['Revision']}")

events = load_events(dataset_dir, split="validation")

print(f"Events columns: {list(events.columns)}")
print(f"Rows: {len(events)}")

# %%
# Per-category counts
# -------------------
# ``files_per_category`` is the number of images taken from each
# category, so the slice is balanced. ``class_name`` is the class name
# ImageNet publishes, synonyms included.

counts = events.groupby(["synset_id", "class_name"]).size()
for (synset, name), count in counts.items():
    print(f"  {synset} {name}: {count} images")
