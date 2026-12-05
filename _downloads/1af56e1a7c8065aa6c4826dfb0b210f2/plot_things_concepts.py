"""
THINGS: concepts from the CC0 edition
=====================================

This example compares the two THINGS image editions, then downloads
four concepts of the CC0 edition and reads the written set back. Use
it when you want to probe a model on THINGS images and set the result
beside human data.

THINGS is 1,854 object concepts, chosen for concreteness and
nameability, with naturalistic images of each. The same concepts are
behind the THINGS-fMRI, THINGS-MEG and THINGS-EEG recordings.

The OSF repository publishes two image sets under different terms, and
``edition`` on :class:`~dnndatasets.ThingsSubsetConfig` chooses between
them. ``"cc0"``, the default, is THINGSplus: one CC0 image per concept,
which you may share. ``"full"`` is the 26,107 images released for
research use only, behind a password whose use accepts the license.

You read the set back with :func:`~dnndatasets.dataset_tree`,
:func:`~dnndatasets.load_dataset_info` and
:func:`~dnndatasets.load_events`. The archive is read over HTTP byte
ranges, so the download transfers the archive's directory and four
images of its 1.2 GB. The output names the drawn concepts, the license
the set records, and one events row per image.
"""

# %%
# Imports
# -------
import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

from dnndatasets.api import dataset_tree, load_dataset_info, load_events
from dnndatasets.base import DownloadConfig
from dnndatasets.vision.things import ThingsDownloader, ThingsSubsetConfig

# %%
# Two editions
# ------------
# Each edition is described before anything is fetched. The records
# differ in size, license, number of images and the credential needed.
# The full edition declares the ``password`` field of
# :class:`~dnndatasets.DownloadConfig` as its credential and names the
# OSF page where you read the license. A download of it without a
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
# Draw the concepts
# -----------------
# Four concepts drawn under the seed, one image each, which is every
# image the CC0 edition holds of a concept. A ``files_per_category``
# above one raises an error for this edition. ``to_suffix`` prints the
# part of the directory name this selection writes: the edition, the
# number of concepts and the images per concept.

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
# The archive's directory is read first. It lists every concept the
# edition holds, the four concepts are drawn from that list, and only
# their images are fetched. The result counts the concepts and the
# images written.

result = ThingsDownloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])

print(f"Set: {dataset_dir.name}")
print(f"Edition: {result['edition']}")
print(f"Concepts: {result['concepts']}, images: {result['images']}")

# %%
# Written set
# -----------
# Images sit under ``stimuli/<concept>/``. THINGS publishes no splits,
# so the set holds one events file, ``events.tsv``, next to the
# citation files under ``sourcedata/citation/``.

print(dataset_tree(dataset_dir))

# %%
# Recorded license
# ----------------
# The two editions' images are under different terms.
# ``dataset_description.json`` records the license of the edition you
# downloaded and the publication to cite for it: THINGSplus for the CC0
# images. A set built from the full edition records its research-only
# terms and the original THINGS paper.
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
# One row per image. ``identity_folder`` and ``class_name`` are the
# concept, ``label`` numbers the drawn concepts from 0 in sorted order,
# and ``source_ref`` is the image's path inside the archive. That path
# traces the image back to the edition it came from.

events = load_events(dataset_dir)

print(f"Columns: {list(events.columns)}")
print(
    events[["class_name", "label", "image", "source_ref"]]
    .to_string(index=False)
)

# %%
# Show the images
# ---------------
# The four images as written. Each is copied byte for byte out of the
# archive, so the file on disk is the file the publisher released.

fig, axes = plt.subplots(1, len(events), figsize=(3 * len(events), 3.2))
for axis, (_, row) in zip(axes, events.iterrows()):
    axis.imshow(Image.open(dataset_dir / row["stim_file"]))
    axis.set_title(row["class_name"])
    axis.axis("off")
fig.tight_layout()
plt.show()
