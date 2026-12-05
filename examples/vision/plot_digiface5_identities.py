"""
DigiFace-1M5: identities drawn from one archive
===============================================

This example draws four identities from the first DigiFace-1M5 archive
and reads the set back. Use it for identity recognition across a large
population, with many identities and few images each.

DigiFace-1M5 is the wide release of DigiFace-1M: 99,999 synthetic,
rendered identities with five images each, published as three zip
archives of 33,333 identities. No image shows a real person. For
verification, use the 72-image release. You choose the identities with
:class:`~dnndatasets.api.DigiFace1M5SubsetConfig`.

.. note::

   A download fetches the whole archive that holds your identities,
   about 3.4 GB for subset 1, however few identities you ask for. It is
   kept in a cache directory of its own, so it is fetched once and read
   by every later build.
"""

import os
import tempfile
from pathlib import Path

from dnndatasets.api import (
    DigiFace1M5Downloader,
    DigiFace1M5SubsetConfig,
    DownloadConfig,
    dataset_tree,
    load_events,
)

# %%
# Subset
# ------
# ``digiface5_subsets=[1]`` draws the identities from the first
# archive, and ``num_identities=4`` asks for four of its 33,333. With
# ``selection_mode="random"``, the downloader draws them under the
# seed; the default, ``"sequential"``, takes the first four identities
# of the archive. ``get_download_urls`` lists the archive the download
# will fetch, and ``get_subset_ranges`` the identities each archive
# holds.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

config = DownloadConfig(
    data_dir=Path(
        tempfile.mkdtemp(prefix="digiface5-identities-", dir=example_root)
    ),
    # The archive is cached here and fetched only once.
    cache_dir=example_root / "digiface5-cache",
    subset_config=DigiFace1M5SubsetConfig(
        digiface5_subsets=[1],
        num_identities=4,
        random_seed=42,
    ),
    show_progress=False,
    verbose=False,
)

downloader = DigiFace1M5Downloader(config=config, selection_mode="random")

archives = [url.rsplit("/", 1)[-1] for url in downloader.get_download_urls()]
first, last = downloader.get_subset_ranges()[1]
print(f"Archives needed: {archives}")
print(f"Identities in archive 1: {first} to {last}")

# %%
# Download
# --------
# The first build fetches the archive into the cache; later builds read
# it from there. The directory name records the archive (``subset-1``)
# and the number of identities (``ids-4``).
#
# .. note::
#
#    The seed and the selection mode are not part of the directory
#    name. Give sets that differ only in them a ``data_dir`` each.

result = downloader.download()
dataset_dir = Path(result["dataset_dir"])

print(f"Set: {dataset_dir.name}")
print(f"Identities: {result['num_identities']}")
print(f"Images: {result['num_stimuli']}")

# %%
# Set layout
# ----------
# :func:`~dnndatasets.api.dataset_tree` prints the set's layout. The images
# sit under ``stimuli/<identity>/`` as the archive holds them, one
# folder per identity named by its number. Identity numbers in this
# release start at 100,000.

print(dataset_tree(dataset_dir))

# %%
# Events file
# -----------
# DigiFace-1M5 publishes no splits, so the set lists its images in
# ``events.tsv``, and :func:`~dnndatasets.api.load_events` reads it as the
# split ``all``. ``identity_folder`` and ``identifier`` hold the
# identity number, and ``source_ref`` the image's path inside the
# archive.

events = load_events(dataset_dir)

print(f"Columns: {list(events.columns)}")
print(f"Rows: {len(events)}")
print(
    events[["identifier", "image", "source_ref"]]
    .head(5)
    .to_string(index=False)
)

# %%
# Images per identity
# -------------------
# Every image of a selected identity is extracted, so each of the four
# holds all five of its images.

for identity, count in (
    events["identifier"].value_counts().sort_index().items()
):
    print(f"  {identity}: {count} images")

# %%
# Classifier targets
# ------------------
# The events have no ``label`` column, and the loader's label methods
# raise an error on this set. To train a classifier, number the
# identities in ``identifier`` from 0 in sorted order and use those
# numbers as targets.

identities = sorted({int(identity) for identity in events["identifier"]})
index_of = {identity: index for index, identity in enumerate(identities)}
targets = events["identifier"].map(index_of)

print(f"Identity to index: {index_of}")
print(f"Targets of the first ten images: {targets.head(10).tolist()}")
