"""
Provenance and version control
==============================

This example builds a small Food-101 set, reads the record it keeps
of its own construction, and places it under DataLad version control.

To rebuild a set you need more than its list of classes. The record
also states how the classes were chosen, under which seed, and which
of the source's splits each item came from. You read it with
:func:`~dnndatasets.api.load_dataset_info`.

.. note::

   Version control needs the ``version-control`` extra and the
   ``git-annex`` binary.
"""

import os
import subprocess
import tempfile
import warnings
from pathlib import Path

from dnndatasets.api import (
    DownloadConfig,
    Food101Downloader,
    Food101SubsetConfig,
    load_dataset_info,
)

# %%
# Subset
# ------
# Name three categories with four images each, split three to one
# between Food-101's ``train`` and ``test`` splits. ``split_ratios``
# names the splits and sizes them, so leave ``splits`` unset.
# ``version_control=True`` places the finished set under DataLad.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

config = DownloadConfig(
    data_dir=Path(
        tempfile.mkdtemp(prefix="provenance-", dir=example_root)
    ),
    subset_config=Food101SubsetConfig(
        categories=["pizza", "sushi", "ice_cream"],
        files_per_category=4,
        random_seed=42,
        split_ratios={"train": 0.75, "test": 0.25},
    ),
    show_progress=False,
    version_control=True,
)

# Some Food-101 JPEGs have truncated EXIF data; silence PIL's warning
# about it during the download.
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", "Truncated File Read")
    result = Food101Downloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])
print(f"Built {result['num_images']} images in {dataset_dir.name}")

# %%
# Subset record
# -------------
# :func:`~dnndatasets.api.load_dataset_info` returns the ``SubsetInfo``
# record as ``subset_info``. ``SplitOrigin`` gives the source of each
# split's items, here Food-101's published splits. ``SplitRatios``
# gives how many items per class come from each: three of the four
# from ``train`` and one from ``test``. ``ItemSelection`` shows that
# the items were drawn under the seed.

info = load_dataset_info(dataset_dir)

print("\nSubsetInfo:")
for key, value in sorted(info.subset_info.items()):
    print(f"  {key}: {value}")

# %%
# Generator record
# ----------------
# ``GeneratedBy`` names the package version that built the set and
# keeps the configuration under its parameter names. You can pass that
# configuration back as keyword arguments to rebuild the set.

generated = info.metadata["GeneratedBy"][0]
print(f"\nVersion: {generated['Version']}")
print(f"Configuration class: {generated['ConfigurationClass']}")
print("Configuration:")
for key, value in sorted(generated["Configuration"].items()):
    if value is not None:
        print(f"  {key}: {value}")

# %%
# Commit history
# --------------
# The set directory is a DataLad dataset. The layout, events files and
# description are committed to git. The images go to git-annex, which
# records a checksum per file without committing its bytes. You read
# the history with git.

print("\nCommit:")
print(
    subprocess.run(
        ["git", "log", "--oneline", "-1"],
        cwd=dataset_dir, capture_output=True, text=True, check=True,
    ).stdout.strip()
)

print("\nThe commit message records the configuration:")
message = subprocess.run(
    ["git", "log", "-1", "--pretty=%B"],
    cwd=dataset_dir, capture_output=True, text=True, check=True,
).stdout.strip()
for line in message.splitlines()[:8]:
    print(f"  {line}")

# %%
# Tracked files
# -------------
# ``git ls-files`` lists the files git tracks. The description and
# events files are committed directly, and the images are annexed
# symlinks.

tracked = subprocess.run(
    ["git", "ls-files"],
    cwd=dataset_dir, capture_output=True, text=True, check=True,
).stdout.strip().splitlines()
metadata = [name for name in tracked if not name.startswith("stimuli/")]
stimuli = [name for name in tracked if name.startswith("stimuli/")]

print(f"\nIn git directly: {sorted(metadata)}")
print(f"Annexed stimulus files: {len(stimuli)}")
print("\nNothing is left uncommitted:")
status = subprocess.run(
    ["git", "status", "--short"],
    cwd=dataset_dir, capture_output=True, text=True, check=True,
).stdout.strip()
print(status or "  (clean)")
