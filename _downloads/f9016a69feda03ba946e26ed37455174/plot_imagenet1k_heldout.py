"""
ImageNet-1K: held-out categories
================================

This example streams two ImageNet-1K sets with disjoint categories and
checks that they share neither a category nor an image. Use it for
zero-shot and transfer evaluations, which only mean something when the
test categories never appear in training. A model that has seen the
test classes can memorize them, and the reported accuracy does not
separate that from generalization.

Three dog-family categories are used for training and two other
dog-family categories are held out. The events files of both sets,
read with :func:`~dnndatasets.load_events`, show that no synset appears
in both. Disjoint categories do not rule out a shared picture, since a
source can hold the same image under two labels.
:func:`~dnndatasets.find_near_duplicates` therefore compares the two
sets image by image. The last section prints how many images the sets
share, and lists them where there are any.

.. note::

   The mirror is gated. Accept its conditions on
   https://huggingface.co/datasets/ILSVRC/imagenet-1k and make a token
   available, for example as the ``HF_TOKEN`` environment variable. The
   perceptual hash needs the ``duplicates`` extra.
"""

# %%
# Imports
# -------
import os
import tempfile
from pathlib import Path

from dnndatasets.api import find_near_duplicates, load_events
from dnndatasets.base import DownloadConfig
from dnndatasets.vision.imagenet1k import (
    ImageNet1KDownloader,
    ImageNet1KSubsetConfig,
)

# %%
# Divide the categories
# ---------------------
# Training categories on one side, held-out categories on the other.
# All five belong to the dog family, so the held-out categories are
# close relatives of the training ones. That makes the evaluation hard.

train_categories = [
    "n02085620",  # Chihuahua
    "n02094114",  # Norfolk terrier
    "n02120079",  # Arctic fox
]

test_categories = [
    "n02091467",  # Norwegian elkhound
    "n02110063",  # Malamute
]

print("Train categories:", train_categories)
print("Test categories:", test_categories)
print(f"Overlap: {set(train_categories) & set(test_categories)}")

# %%
# Download the pools
# ------------------
# Three validation images per category, streamed, each pool in a
# directory of its own.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

pool_dirs = []
for categories, prefix in (
    (train_categories, "imagenet1k-train-"),
    (test_categories, "imagenet1k-heldout-"),
):
    # verbose=False hides the stream's report of every hundred rows.
    config = DownloadConfig(
        data_dir=Path(tempfile.mkdtemp(prefix=prefix, dir=example_root)),
        subset_config=ImageNet1KSubsetConfig(
            categories=categories,
            files_per_category=3,
            splits=["validation"],
            streaming=True,
            random_seed=42,
        ),
        show_progress=False,
        verbose=False,
    )
    result = ImageNet1KDownloader(config=config).download()
    pool_dirs.append(Path(result["dataset_dir"]))

train_dir, test_dir = pool_dirs

# %%
# Written pools
# -------------
# The synsets read back from both events files confirm the division.
# An empty list of shared synsets means no category is on both sides.

classes = {}
for name, dataset_dir in (("Train", train_dir), ("Held out", test_dir)):
    events = load_events(dataset_dir, split="validation")
    classes[name] = set(events["synset_id"])
    print(f"\n{name}: {dataset_dir.name}, {len(events)} images")
    for class_name, count in (
        events["class_name"].value_counts().sort_index().items()
    ):
        print(f"  {class_name}: {count}")

print(f"\nShared synsets: {sorted(classes['Train'] & classes['Held out'])}")

# %%
# Shared images
# -------------
# :func:`~dnndatasets.find_near_duplicates` reports every pair of images
# the two sets share. It finds byte-identical copies from the checksums
# each set's manifest records, and near-copies by perceptual hash. An
# empty table means no image of the held-out pool appears in the
# training pool. In a listed pair, ``distance`` is the number of bits
# in which the two perceptual hashes differ, and ``identical`` is True
# when the files are byte for byte the same.

shared = find_near_duplicates(train_dir, test_dir)

print(
    f"{len(shared)} shared images, "
    f"{int(shared['identical'].sum())} of them byte-identical"
)
if len(shared):
    print(shared.to_string(index=False))
