"""
DigiFace-1M: identity subset
============================

This example downloads three DigiFace-1M identities at five images
each and reads the written set back. Use it as a first look at the
dataset before you build the slice your face recognition experiment
needs: a number of identities and a number of images per identity.

DigiFace-1M72 holds 720 000 synthetic face images across 10 000
identities, about 15 GB published as five zip archives of about
2.9 GB and 2 000 identities each.

You specify the slice with :class:`~dnndatasets.DigiFace1M72SubsetConfig`
and :class:`~dnndatasets.DownloadConfig`, and read the set back with
:func:`~dnndatasets.dataset_tree` and :func:`~dnndatasets.load_events`.
The output names the archive the selection needs before anything is
fetched, the set's layout, and one events row per image with the
identity it shows.

.. note::

   The archive holding the selected identities is fetched whole, about
   2.9 GB for subset 1, however few identities you ask for. Every
   DigiFace example reads it from one shared cache directory, so it is
   fetched once.
"""

# %%
# Imports
# -------
import os
import tempfile
from pathlib import Path

from dnndatasets.api import dataset_tree, load_events
from dnndatasets.base import DownloadConfig
from dnndatasets.vision.digiface1m72 import (
    DigiFace1M72Downloader,
    DigiFace1M72SubsetConfig,
)

# %%
# Specify the slice
# -----------------
# Three identities at five images each are enough to inspect the
# directory layout and the events file. ``digiface72_subsets=[1]``
# keeps the identities inside the first archive, and the seed returns
# the same three identities on every run. ``get_download_urls`` names
# the archives the selection needs, the files a download will fetch.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

data_dir = Path(
    tempfile.mkdtemp(prefix="digiface-basic-", dir=example_root)
)

subset_config = DigiFace1M72SubsetConfig(
    digiface72_subsets=[1],
    num_identities=3,
    files_per_category=5,
    random_seed=42,
)

config = DownloadConfig(
    data_dir=data_dir,
    # The archive is cached here and fetched only once.
    cache_dir=example_root / "digiface-cache",
    subset_config=subset_config,
    show_progress=False,
)

downloader = DigiFace1M72Downloader(config=config)
archives = [url.rsplit("/", 1)[-1] for url in downloader.get_download_urls()]
print(f"Archives needed: {archives}")

# %%
# Download
# --------
# The first run fetches the archive into the shared cache, and later
# runs read it from there. The directory name records the archive
# (``subset-1``), the number of identities (``ids-3``) and the images
# per identity (``fpc-5``).

result = downloader.download()
dataset_dir = Path(result["dataset_dir"])

print(f"\nSet: {dataset_dir.name}")
print(f"Identities: {result['num_identities']}")
print(f"Images per identity: {result['files_per_identity']}")

# %%
# Written set
# -----------
# Images are written under ``stimuli/id_<number>/``, one folder per
# identity, named after the identity's number in the archive.

print(dataset_tree(dataset_dir))

# %%
# Events file
# -----------
# A set built without splits lists its images in ``events.tsv``, one
# row per image, with the identity it shows and its place in the
# archive. :func:`~dnndatasets.load_events` reads it as the split
# ``all``, and ``split`` reads ``n/a``, since nothing was cut.

events = load_events(dataset_dir)

print(f"Events columns: {list(events.columns)}")
print(f"Rows: {len(events)}")
print(f"First source_ref: {events['source_ref'].iloc[0]}")

# %%
# Per-identity counts
# -------------------
# ``files_per_category`` is the number of images taken from each
# identity, so the slice is balanced: five of each identity's 72.

for identity, count in (
    events["identity_folder"].value_counts().sort_index().items()
):
    print(f"  {identity}: {count} images")
