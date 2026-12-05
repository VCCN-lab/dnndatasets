"""
THINGS: concepts from the CC0 edition
=====================================

This example compares the two THINGS image editions, then downloads
four concepts of the CC0 edition and reads the set back. Use it to
probe a model on THINGS images and set the result beside human data.

THINGS has 1,854 concrete, nameable object concepts with naturalistic
images of each, the concepts behind the THINGS-fMRI, THINGS-MEG and
THINGS-EEG recordings. The OSF repository publishes two image sets
under different terms, and ``edition`` on
:class:`~dnndatasets.api.ThingsSubsetConfig` chooses between them.
``"cc0"``, the default, is THINGSplus: one CC0 image per concept, which
you may share. ``"full"`` is the 26,107 images released for research
use only, behind a password whose use accepts the license.
"""

import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

from dnndatasets.api import (
    DownloadConfig,
    ThingsDownloader,
    ThingsSubsetConfig,
    dataset_tree,
    load_dataset_info,
    load_events,
)

# %%
# Two editions
# ------------
# Each edition is described before anything is fetched: its number of
# images, size, license and the credential it needs. The full edition
# declares the ``password`` field of
# :class:`~dnndatasets.api.DownloadConfig` as its credential and names the
# OSF page where you read the license. Downloading it without a
# password raises an error before the archive is contacted.

for edition in ("cc0", "full"):
    described = ThingsDownloader(
        config=DownloadConfig(
            subset_config=ThingsSubsetConfig(edition=edition)
        )
    ).info
    access = described.access
    print(f"{edition}: {described.num_samples} images, "
          f"{described.size_gb} GB")
    print(f"  license: {described.license}")
    print(f"  credential: {access.credential if access else 'none'}")

# %%
# Subset
# ------
# Draw four concepts under the seed with one image each, every image
# the CC0 edition holds of a concept. A ``files_per_category`` above
# one raises an error for this edition. ``to_suffix`` prints the part
# of the directory name this subset writes: the edition, the number of
# concepts and the images per concept.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

subset_config = ThingsSubsetConfig(
    edition="cc0",
    num_categories=4,
    files_per_category=1,
    random_seed=17,
)
print(f"suffix: {subset_config.to_suffix()}")

config = DownloadConfig(
    data_dir=Path(tempfile.mkdtemp(prefix="things-", dir=example_root)),
    subset_config=subset_config,
    show_progress=False,
    verbose=False,
)

# %%
# Download
# --------
# The download reads the archive over HTTP byte ranges. It fetches the
# archive's directory, draws the four concepts from the concepts it
# lists, and fetches only their images: four images of the 1.2 GB
# archive. The result counts the concepts and the images written.

result = ThingsDownloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])

print(f"Set: {dataset_dir.name}")
print(f"Edition: {result['edition']}")
print(f"Concepts: {result['concepts']}, images: {result['images']}")

# %%
# Set layout
# ----------
# :func:`~dnndatasets.api.dataset_tree` prints the set's layout. The images
# sit under ``stimuli/<concept>/``. THINGS publishes no splits, so the
# set holds one events file, ``events.tsv``, next to the citation files
# under ``sourcedata/citation/``.

print(dataset_tree(dataset_dir))

# %%
# Recorded license
# ----------------
# :func:`~dnndatasets.api.load_dataset_info` reads the set's
# ``dataset_description.json``. It records the license of the edition
# you downloaded and the publication to cite for it: THINGSplus for the
# CC0 images. A set built from the full edition records its
# research-only terms and the original THINGS paper.
#
# .. warning::
#
#    Building a set from the full edition raises a warning that the
#    set may not be shared.

info = load_dataset_info(dataset_dir)
print(f"License: {info.license}")
print(f"Cite: {info.metadata['HowToAcknowledge']}")
print(f"Splits: {info.available_splits}")

# %%
# Events file
# -----------
# :func:`~dnndatasets.api.load_events` reads one row per image.
# ``identity_folder`` and ``class_name`` hold the concept, ``label``
# numbers the drawn concepts from 0 in sorted order, and ``source_ref``
# is the image's path inside the archive, which traces the image back
# to its edition.

events = load_events(dataset_dir)

print(f"Columns: {list(events.columns)}")
print(
    events[["class_name", "label", "image", "source_ref"]]
    .to_string(index=False)
)

# %%
# Images
# ------
# The four images as written, each copied byte for byte out of the
# archive.

fig, axes = plt.subplots(1, len(events), figsize=(3 * len(events), 3.2))
for axis, (_, row) in zip(axes, events.iterrows()):
    axis.imshow(Image.open(dataset_dir / row["stim_file"]))
    axis.set_title(row["class_name"])
    axis.axis("off")
fig.tight_layout()
plt.show()
