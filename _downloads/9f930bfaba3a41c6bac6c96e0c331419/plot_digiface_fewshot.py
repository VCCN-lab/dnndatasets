"""
DigiFace-1M: 1-, 3- and 5-shot support sets
===========================================

This example builds three DigiFace-1M support sets from the same five
identities, at one, three and five images per identity. Use it to set
up a few-shot face recognition experiment, where you ask how well a
model tells identities apart after seeing only a handful of examples
per person.

The events files, read with :func:`~dnndatasets.load_events`, confirm
that the three sets hold the same identities and that each smaller
support set is contained in the larger ones. The shot count is the
only thing that changes between them.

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
)

# %%
# Download the support sets
# -------------------------
# Five identities from the first archive, with the same seed for every
# shot count. Only ``files_per_category`` changes. Each set goes to a
# directory of its own.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

run_dir = Path(tempfile.mkdtemp(prefix="digiface-fewshot-", dir=example_root))

support_sets = {}
for shots in (1, 3, 5):
    config = DownloadConfig(
        data_dir=run_dir / f"{shots}shot",
        # The archive is cached here and fetched only once.
        cache_dir=example_root / "digiface-cache",
        subset_config=DigiFace1M72SubsetConfig(
            digiface72_subsets=[1],
            num_identities=5,
            files_per_category=shots,
            random_seed=42,
        ),
        show_progress=False,
    )
    result = DigiFace1M72Downloader(config=config).download()
    dataset_dir = Path(result["dataset_dir"])
    print(f"{shots}-shot: {dataset_dir.name}")
    support_sets[shots] = load_events(dataset_dir)

# %%
# Images per identity
# -------------------
# Every identity contributes as many images as the shot count, so each
# set is balanced across its identities.

for shots, events in support_sets.items():
    per_identity = events["identity_folder"].value_counts()
    print(
        f"{shots}-shot: {events['identity_folder'].nunique()} identities, "
        f"{sorted(per_identity.unique().tolist())} images each, "
        f"{len(events)} images in all"
    )

# %%
# Shared identity pool
# --------------------
# The identities read back from the events files are the same five in
# all three sets. The images are taken in archive order, so each
# smaller support set is contained in the larger ones.

identities = {
    shots: set(events["identity_folder"])
    for shots, events in support_sets.items()
}
images = {
    shots: set(events["source_ref"])
    for shots, events in support_sets.items()
}

same_identities = identities[1] == identities[3] == identities[5]

print(f"Identities: {sorted(identities[5])}")
print(f"Same identities in all three: {same_identities}")
print(f"1-shot images within 3-shot: {images[1] <= images[3]}")
print(f"3-shot images within 5-shot: {images[3] <= images[5]}")
