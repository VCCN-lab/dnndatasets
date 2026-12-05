"""
ImageNet-1K: train and validation by streaming
==============================================

This example streams three ImageNet-1K categories from the train and
the validation split and reads both events files back with one
:class:`~dnndatasets.api.DNNDatasetLoader`. Use it when you train on one
split and check early stopping on the other.

With ``streaming=True`` on the subset configuration, each split is
read row by row from the Hugging Face mirror, and only the selected
images are written. Each split gets its own events file and stimulus
directory.

.. note::

   The mirror is gated. Accept its conditions on
   https://huggingface.co/datasets/ILSVRC/imagenet-1k and make a token
   available, for example as the ``HF_TOKEN`` environment variable.
"""

import os
import tempfile
from pathlib import Path

from dnndatasets.api import (
    DNNDatasetLoader,
    DownloadConfig,
    ImageNet1KDownloader,
    ImageNet1KSubsetConfig,
)

# %%
# Subset
# ------
# Name the categories and both splits. ``files_per_category`` applies to
# each split, so each split holds three images per category. A stream
# reads the 1.28 million training images in the source's order. The
# three categories here (tench, goldfish and great white shark) come
# first in ImageNet's label order, and the stream reaches them early
# when the source lists the split by class.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

data_dir = Path(
    tempfile.mkdtemp(prefix="imagenet1k-multisplit-", dir=example_root)
)

subset_config = ImageNet1KSubsetConfig(
    categories=["n01440764", "n01443537", "n01484850"],
    files_per_category=3,
    splits=["train", "validation"],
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
# One call streams both splits. The directory name joins them as
# ``split-train+validation``, in the order you requested them, and ends
# in ``_stream``.

result = ImageNet1KDownloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])

print(f"Set: {dataset_dir.name}")
print(f"Splits: {result['splits']}")
print(
    f"Downloaded {result['num_images']} images "
    f"across {result['num_categories']} categories"
)

# %%
# Images per split
# ----------------
# Each split has its own events file, and its images sit under
# ``stimuli/<split>/``. The loader reads a split by name.
# ``source_ref`` gives the split and the image's position in it. With
# the revision the set records, it locates the image in the source.

loader = DNNDatasetLoader(dataset_dir)
print(f"Splits on disk: {loader.info.available_splits}")

classes_per_split = {}
for split in result["splits"]:
    events = loader.load_events(split)
    classes_per_split[split] = set(events["class_name"])
    print(f"\n{split}: {len(events)} images")
    for name, count in events["class_name"].value_counts().items():
        print(f"  {name}: {count}")
    print(f"  first source_ref: {events['source_ref'].iloc[0]}")

# %%
# Shared classes
# --------------
# Compare the categories in the events files of the two splits.

train_classes = classes_per_split["train"]
validation_classes = classes_per_split["validation"]
print(f"Same classes in both splits: {train_classes == validation_classes}")
