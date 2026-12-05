"""
FSD50K: multi-label clips
=========================

This example downloads a small selection of the FSD50K evaluation split
and counts the labels its clips carry. Use it to see how a multi-label
selection behaves before you build a larger one.

FSD50K clips carry one or more labels from the AudioSet ontology. A
clip kept for one of its labels keeps all of them, so a multi-label
selection holds more labels than you asked for. Here three categories
are selected, and every label of every kept clip comes along. The
labels are read with :func:`~dnndatasets.load_events` from the events
file the download wrote.

.. note::

   FSD50K is published on Zenodo as archives with no per-category
   download. The evaluation audio is a two-part split archive of
   several GB. It is fetched, merged and unpacked once into a cache
   directory that later runs reuse. Merging needs the ``zip`` command
   line tool.
"""

# %%
# Imports
# -------
import os
import tempfile
from collections import Counter
from pathlib import Path

from dnndatasets.api import load_events
from dnndatasets.audition.fsd50k import Fsd50kDownloader, Fsd50kSubsetConfig
from dnndatasets.base import DownloadConfig

# %%
# Select categories in a multi-label set
# --------------------------------------
# Three of the 200 categories, drawn under the seed, and three clips
# for each. A clip is kept when any of its labels is among the three,
# and its full label set is written out. A clip counts towards every
# label it carries. A selected category that labels fewer clips than
# ``files_per_category`` raises an error.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

data_dir = Path(tempfile.mkdtemp(prefix="fsd50k-", dir=example_root))

subset_config = Fsd50kSubsetConfig(
    splits=["eval"],
    num_categories=3,
    files_per_category=3,
    random_seed=42,
)

config = DownloadConfig(
    data_dir=data_dir,
    # The archives are cached here and fetched only once.
    cache_dir=example_root / "fsd50k-cache",
    subset_config=subset_config,
    show_progress=False,
)

# %%
# Download
# --------
# The ground truth and the evaluation audio come from the Zenodo
# record. Each file is checked against the MD5 sum the record
# publishes, and a mismatch raises an error. ``samples_per_split``
# counts the clips written per split, and ``vocabulary`` is the
# dataset's full class list.

result = Fsd50kDownloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])

print(f"Set: {dataset_dir.name}")
print(f"Clips written: {result['num_samples']}")
print(f"Clips per split: {result['samples_per_split']}")
print(f"Vocabulary: {len(result['vocabulary'])} classes")

# %%
# Written events
# --------------
# The published ground truth separates labels with commas. The events
# file separates them with semicolons, the separator the package uses
# for every multi-valued column. The row printed is the clip carrying
# the most labels. The published ground truth also gives a clip the
# ontology classes above its own: a clip labeled ``Meow`` also carries
# ``Cat``, ``Domestic_animals_and_pets`` and ``Animal``.

events = load_events(dataset_dir, split="eval")
labels = events["labels"].str.split(";")

most_labeled = events.loc[labels.str.len().idxmax(), "labels"]

print(f"Events columns: {list(events.columns)}")
print(f"\nA multi-label row reads:\n  {most_labeled}")

# %%
# Labels per clip
# ---------------
# The number of labels each written clip carries.

labels_per_clip = labels.str.len().value_counts().sort_index()
for count, clips in labels_per_clip.items():
    print(f"  {count} labels: {clips} clips")

# %%
# Label frequencies
# -----------------
# Every label the written clips carry, with the number of clips it
# labels. The three selected categories label at least three clips
# each. The other labels came along with the clips kept for them.

frequencies = Counter(label for clip in labels for label in clip)
print(
    f"{len(frequencies)} distinct labels across {len(events)} clips, "
    f"for {subset_config.num_categories} selected categories"
)
for label, clips in frequencies.most_common():
    print(f"  {label}: {clips}")
