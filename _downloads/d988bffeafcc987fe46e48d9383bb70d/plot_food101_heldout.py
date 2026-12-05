"""
Food-101: held-out cuisines
===========================

This example builds a training pool of Western dishes and a test pool
of Asian dishes, then checks from the events files that the two share
no category. Use it when you want to measure how a food classifier
copes with a cuisine it never saw in training.

A classifier trained only on Western dishes can mistake sushi for ice
cream once deployed in Tokyo. To measure that domain gap, the train and
test pools need to come from different cuisines. The category lists in
the code are your request; the events files, read with
:func:`~dnndatasets.load_events`, list the contents of the sets.
"""

# %%
# Imports
# -------
import os
import tempfile
from pathlib import Path

from dnndatasets.api import load_events
from dnndatasets.base import DownloadConfig
from dnndatasets.vision.food101 import Food101Downloader, Food101SubsetConfig

# %%
# Divide the categories
# ---------------------
# Western dishes to train on, Asian dishes to test on. The overlap
# printed here is the overlap of the request.

train_categories = ["pizza", "hamburger", "french_fries"]
test_categories = ["sushi", "ramen"]

print("Train categories (Western):", train_categories)
print("Test categories (Asian):", test_categories)
print(f"Overlap: {set(train_categories) & set(test_categories)}")

# %%
# Download the training pool
# --------------------------
# Three images per category from Food-101's ``train`` split, in a
# directory of its own.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

train_config = DownloadConfig(
    data_dir=Path(
        tempfile.mkdtemp(prefix="food101-pool-", dir=example_root)
    ),
    subset_config=Food101SubsetConfig(
        categories=train_categories,
        files_per_category=3,
        split="train",
        random_seed=42,
    ),
    show_progress=False,
)
train_result = Food101Downloader(config=train_config).download()
train_dir = Path(train_result["dataset_dir"])

# %%
# Download the held-out pool
# --------------------------
# The held-out pool comes from ``test``, the split Food-101 publishes
# for evaluation.

test_config = DownloadConfig(
    data_dir=Path(
        tempfile.mkdtemp(prefix="food101-pool-", dir=example_root)
    ),
    subset_config=Food101SubsetConfig(
        categories=test_categories,
        files_per_category=3,
        split="test",
        random_seed=42,
    ),
    show_progress=False,
)
test_result = Food101Downloader(config=test_config).download()
test_dir = Path(test_result["dataset_dir"])

# %%
# Written pools
# -------------
# Each pool's events file lists its images by class. Every category
# holds the three images you asked for.

events = {
    "Train": load_events(train_dir, split="train"),
    "Test": load_events(test_dir, split="test"),
}

for name, table in events.items():
    print(f"\n{name}: {len(table)} images")
    for category, count in (
        table["class_name"].value_counts().sort_index().items()
    ):
        print(f"  {category}: {count}")

# %%
# Class overlap in the events files
# ---------------------------------
# The class names read back from both events files confirm the
# division. An empty set of shared classes means the evaluation covers
# only categories the model never trained on.

train_names = set(events["Train"]["class_name"])
test_names = set(events["Test"]["class_name"])

print(f"\nTrain classes: {sorted(train_names)}")
print(f"Test classes:  {sorted(test_names)}")
print(f"Shared classes: {sorted(train_names & test_names)}")
