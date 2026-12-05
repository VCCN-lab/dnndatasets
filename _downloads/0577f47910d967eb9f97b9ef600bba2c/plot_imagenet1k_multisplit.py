"""
ImageNet-1K: train and validation by streaming
==============================================

This example streams three ImageNet-1K categories from both the train
and the validation split and reads the two events files back with one
:class:`~dnndatasets.DNNDatasetLoader`. Use it when your training loop
needs train for gradient steps and validation for the early-stopping
check.

With ``streaming=True`` on the subset configuration, each split is
read row by row from the Hugging Face mirror, and only the selected
images are written. The output shows one events file and one stimulus
directory per split, the position in the source split each image came
from, and the same classes on both sides.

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

from dnndatasets.api import DNNDatasetLoader
from dnndatasets.base import DownloadConfig
from dnndatasets.vision.imagenet1k import (
    ImageNet1KDownloader,
    ImageNet1KSubsetConfig,
)

# %%
# Stream the train and validation splits
# --------------------------------------
# ``files_per_category`` applies to each split, so each split holds
# three images per category. The train split holds 1.28 M images, and a
# stream reads it in the source's order. The three categories are the
# first three of ImageNet's label order (tench, goldfish, great white
# shark), which the stream reaches early when the source lists that
# split by class.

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
# Both splits are streamed in one call. The directory name joins them
# as ``split-train+validation``, in the order you requested them, and
# ends in ``_stream``.

result = ImageNet1KDownloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])

print(f"Set: {dataset_dir.name}")
print(f"Splits: {result['splits']}")
print(
    f"Downloaded {result['num_images']} images "
    f"across {result['num_categories']} categories"
)

# %%
# Per-split counts
# ----------------
# Each split has its own events file, and its images sit under
# ``stimuli/<split>/``. The loader reads a split by name.
# ``source_ref`` names the split and each image's position in it, so
# you can find an image again in the source at the revision the set
# records.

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
# Classes across splits
# ---------------------
# The events files of both splits hold the same categories, so a model
# trained on one split is evaluated on the classes it learned.

train_classes = classes_per_split["train"]
validation_classes = classes_per_split["validation"]
print(f"Same classes in both splits: {train_classes == validation_classes}")
