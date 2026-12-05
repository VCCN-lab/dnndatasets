"""
DigiFace-1M: non-overlapping train and test identities
======================================================

This example builds a DigiFace-1M training set and a test set that
shares none of its identities. Use it to set up a face verification
experiment, where the model sees identities at test time that it never
trained on and decides if two images show the same person.

Different random seeds do not guarantee different identities. The test
set is therefore built with ``exclude_existing_dataset``, which reads
the identities of the training set on disk and leaves them out. The
events files, read with :func:`~dnndatasets.load_events`, confirm it:
the last lines print the identities the two sets share, none, and a
``Disjoint`` flag.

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
# Both sets come from the first archive and go to directories of their
# own, with the archive read from the shared cache.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

run_dir = Path(
    tempfile.mkdtemp(prefix="digiface-verification-", dir=example_root)
)

# %%
# Download the training pool
# --------------------------
# Three identities, five images each. Any identity in this set is one
# the model learns, so none of them may appear on the test side.

train_config = DownloadConfig(
    data_dir=run_dir / "train",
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
train_result = DigiFace1M72Downloader(config=train_config).download()
train_dir = Path(train_result["dataset_dir"])

# %%
# Download the held-out verification pool
# ---------------------------------------
# Two identities, three images each. ``exclude_existing_dataset`` reads
# the identities out of the training set on disk, and the draw replaces
# any of them with an identity the training set does not hold.
# ``get_digiface1m72_config`` attaches that exclusion to the subset
# configuration.

test_config = DownloadConfig(
    data_dir=run_dir / "test",
    cache_dir=example_root / "digiface-cache",
    subset_config=get_digiface1m72_config(
        subsets=[1], n_ids=2, files_per_identity=3, random_seed=100,
        exclude_existing_dataset=str(train_dir),
    ).subset_config,
    show_progress=False,
)
test_result = DigiFace1M72Downloader(config=test_config).download()
test_dir = Path(test_result["dataset_dir"])

# %%
# Identity sets
# -------------
# The identities read back from the two events files.

identities = {}
for name, dataset_dir in (("Train", train_dir), ("Test", test_dir)):
    events = load_events(dataset_dir)
    identities[name] = set(events["identity_folder"])
    print(
        f"{name}: {dataset_dir.name}, {len(events)} images, "
        f"identities {sorted(identities[name])}"
    )

shared = identities["Train"] & identities["Test"]
print(f"\nShared identities: {sorted(shared)}")
print(f"Disjoint: {not shared}")
