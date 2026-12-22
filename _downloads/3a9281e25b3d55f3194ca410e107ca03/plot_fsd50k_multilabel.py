"""
FSD50K: multi-label clips
=========================

This example downloads clips of three FSD50K categories from the
evaluation split and counts the labels the clips carry.

FSD50K clips carry one or more labels from the AudioSet ontology. A
clip kept for one of its labels keeps all of them, so the set holds
more labels than the categories you select. You select categories with
:class:`~dnndatasets.api.Fsd50kSubsetConfig` and read the labels with
:func:`~dnndatasets.api.load_events`.

.. note::

   FSD50K is published on Zenodo as archives, with no download per
   category. The evaluation audio is a split archive in two parts,
   several GB in all. It is fetched, merged and unpacked once into a
   cache directory that later runs reuse. Merging needs the ``zip``
   command line tool.
"""

import os
import tempfile
from collections import Counter
from pathlib import Path

from dnndatasets.api import (
    DownloadConfig,
    Fsd50kDownloader,
    Fsd50kSubsetConfig,
    load_events,
)

# %%
# Subset
# ------
# You draw three of the 200 categories under the seed and ask for three
# clips each. A clip is kept when any of its labels is among the three,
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
# counts the clips written per split, and ``vocabulary`` lists every
# class of the dataset.

result = Fsd50kDownloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])

print(f"Set: {dataset_dir.name}")
print(f"Clips written: {result['num_samples']}")
print(f"Clips per split: {result['samples_per_split']}")
print(f"Vocabulary: {len(result['vocabulary'])} classes")

# %%
# Events file
# -----------
# The published ground truth separates labels with commas. The events
# file holds them in ``category`` and separates them with semicolons,
# as in every multi-valued column dnndatasets writes. The row printed
# is the clip with the most labels.
# The ground truth also gives a clip the ontology classes above its
# own: a clip labeled ``Meow`` also carries ``Cat``,
# ``Domestic_animals_and_pets`` and ``Animal``.

events = load_events(dataset_dir, split="eval")
labels = events["category"].str.split(";")

most_labeled = events.loc[labels.str.len().idxmax(), "category"]

print(f"Events columns: {list(events.columns)}")
print(f"\nA multi-label row reads:\n  {most_labeled}")

# %%
# Labels per clip
# ---------------
# The number of labels on each clip in the set.

labels_per_clip = labels.str.len().value_counts().sort_index()
for count, clips in labels_per_clip.items():
    print(f"  {count} labels: {clips} clips")

# %%
# Label frequencies
# -----------------
# Every label on the clips in the set, with the number of clips it
# labels. Each selected category labels at least three clips; the
# other labels came along with the clips kept for them.

frequencies = Counter(label for clip in labels for label in clip)
print(
    f"{len(frequencies)} distinct labels across {len(events)} clips, "
    f"for {subset_config.num_categories} selected categories"
)
for label, clips in frequencies.most_common():
    print(f"  {label}: {clips}")
