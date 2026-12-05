"""
DigiFace-1M: identity subset
============================

This example downloads five images each of three DigiFace-1M identities
and reads the set back.

DigiFace-1M72 has 720,000 synthetic face images of 10,000 identities,
about 15 GB published as five zip archives of about 2.9 GB and 2,000
identities each. You choose identities and the number of images per
identity with :class:`~dnndatasets.api.DigiFace1M72SubsetConfig`, and hand
it to the downloader in a :class:`~dnndatasets.api.DownloadConfig`.

.. note::

   A download fetches the whole archive that holds your identities,
   about 2.9 GB for subset 1, however few identities you ask for. Every
   DigiFace example reads it from one shared cache directory, so it is
   fetched once.
"""

import os
import tempfile
from pathlib import Path

from dnndatasets.api import (
    DigiFace1M72Downloader,
    DigiFace1M72SubsetConfig,
    DownloadConfig,
    dataset_tree,
    load_events,
)

# %%
# Subset
# ------
# Name the archive, the number of identities and the images per
# identity. ``digiface72_subsets=[1]`` draws the identities from the
# first archive, and ``random_seed`` fixes which three you get.
# ``get_download_urls`` lists the archives the download will fetch.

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
# The first run fetches the archive into the shared cache; later runs
# read it from there. The directory name records the archive
# (``subset-1``), the number of identities (``ids-3``) and the images
# per identity (``fpc-5``).

result = downloader.download()
dataset_dir = Path(result["dataset_dir"])

print(f"\nSet: {dataset_dir.name}")
print(f"Identities: {result['num_identities']}")
print(f"Images per identity: {result['files_per_identity']}")

# %%
# Set layout
# ----------
# :func:`~dnndatasets.api.dataset_tree` prints the set's layout. The images
# sit under ``stimuli/id_<number>/``, one folder per identity, named
# after the identity's number in the archive.

print(dataset_tree(dataset_dir))

# %%
# Events file
# -----------
# A set without splits lists its images in ``events.tsv``, and
# :func:`~dnndatasets.api.load_events` reads it as the split ``all``. Each
# row describes one image: the identity it shows and its place in the
# archive. The ``split`` column reads ``n/a``, since nothing was cut.

events = load_events(dataset_dir)

print(f"Events columns: {list(events.columns)}")
print(f"Rows: {len(events)}")
print(f"First source_ref: {events['source_ref'].iloc[0]}")

# %%
# Images per identity
# -------------------
# ``files_per_category`` applies to every identity, so each one holds
# five of its 72 images.

for identity, count in (
    events["identity_folder"].value_counts().sort_index().items()
):
    print(f"  {identity}: {count} images")
