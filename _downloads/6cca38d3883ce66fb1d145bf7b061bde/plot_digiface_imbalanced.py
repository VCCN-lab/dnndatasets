"""
DigiFace-1M: balanced and imbalanced identity pools
===================================================

This example builds a balanced DigiFace-1M pool and a skewed one, then
measures the skew from the events files. Use it when you want to test
how a face recognition model copes with uneven identity counts.

Real face recognition data is rarely balanced: some identities carry
hundreds of photos, others only a handful. A direct test is to train
on a skewed pool from the start. ``files_per_category`` sets one count
for every identity in a download, so the skewed pool is assembled from
two downloads with different counts.

The events files, read with :func:`~dnndatasets.load_events`, give the
images per identity. The ratio of the largest identity to the
smallest, printed last, is 1.0 for the balanced pool and 2.5 for the
skewed one.

.. note::

   The archive holding the identities is fetched whole, about 2.9 GB
   for subset 1. Every DigiFace example reads it from one shared cache
   directory, so it is fetched once.
"""

# %%
# Imports
# -------
import os
import tempfile
from pathlib import Path

import pandas as pd

from dnndatasets.api import load_events
from dnndatasets.base import DownloadConfig
from dnndatasets.vision.digiface1m72 import (
    DigiFace1M72Downloader,
    DigiFace1M72SubsetConfig,
    get_digiface1m72_config,
)

# %%
# Download location
# -----------------
# Every pool comes from the first archive and goes to a directory of
# its own, with the archive read from the shared cache.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

run_dir = Path(
    tempfile.mkdtemp(prefix="digiface-imbalanced-", dir=example_root)
)

# %%
# Download the balanced pool
# --------------------------
# Three identities, five images each. Every class carries the same
# weight when a loss is averaged over the batch.

balanced_config = DownloadConfig(
    data_dir=run_dir / "balanced",
    # The archive is cached here and fetched only once.
    cache_dir=example_root / "digiface-cache",
    subset_config=DigiFace1M72SubsetConfig(
        digiface72_subsets=[1],
        num_identities=3,
        files_per_category=5,
        random_seed=42,
    ),
    show_progress=False,
)
balanced_result = DigiFace1M72Downloader(config=balanced_config).download()
balanced_dir = Path(balanced_result["dataset_dir"])

# %%
# Download the imbalanced pool
# ----------------------------
# Two identities with five images, then two further identities with two
# images. Different seeds do not guarantee different identities, so the
# second part is built with ``get_digiface1m72_config`` and
# ``exclude_existing_dataset`` pointing at the first. That leaves the
# first part's identities out.

majority_config = DownloadConfig(
    data_dir=run_dir / "majority",
    cache_dir=example_root / "digiface-cache",
    subset_config=get_digiface1m72_config(
        subsets=[1], n_ids=2, files_per_identity=5, random_seed=42,
    ).subset_config,
    show_progress=False,
)
majority_result = DigiFace1M72Downloader(config=majority_config).download()
majority_dir = Path(majority_result["dataset_dir"])

minority_config = DownloadConfig(
    data_dir=run_dir / "minority",
    cache_dir=example_root / "digiface-cache",
    subset_config=get_digiface1m72_config(
        subsets=[1], n_ids=2, files_per_identity=2, random_seed=43,
        exclude_existing_dataset=str(majority_dir),
    ).subset_config,
    show_progress=False,
)
minority_result = DigiFace1M72Downloader(config=minority_config).download()
minority_dir = Path(minority_result["dataset_dir"])

# %%
# Images per identity
# -------------------
# The counts come from the events files. The ratio of the largest
# identity to the smallest is the skew a trainer sees. The imbalanced
# pool holds four identities, none of them in both parts, as the
# exclusion above guarantees.

pools = {
    "Balanced": load_events(balanced_dir),
    "Imbalanced": pd.concat(
        [load_events(majority_dir), load_events(minority_dir)]
    ),
}

for name, events in pools.items():
    counts = events["identity_folder"].value_counts().sort_index()
    print(f"\n{name}: {counts.sum()} images, {len(counts)} identities")
    for identity, count in counts.items():
        print(f"  {identity}: {count}")
    print(f"  largest / smallest: {counts.max() / counts.min():.1f}")
