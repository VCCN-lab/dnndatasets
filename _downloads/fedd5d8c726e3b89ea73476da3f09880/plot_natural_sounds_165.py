"""
Natural-Sounds-165: published categories
========================================

This example lists the published categories of Natural-Sounds-165,
downloads two of them, and reads back the clips with
:func:`~dnndatasets.load_events`. Use it when you want the stimuli of
Norman-Haignere et al. (2015) grouped by the categories listeners gave
them.

Listeners assigned each of the 165 natural sounds to one of eleven
categories. The archive itself is one flat directory, so the
assignment is published separately and fetched alongside it. The
output shows how many stimuli each category holds, and that every
stimulus is a two-second clip at one sample rate. The whole stimulus
set is about 50 MB, so this example downloads it.
"""

# %%
# Imports
# -------
import os
import tempfile
from pathlib import Path

from dnndatasets.api import load_events
from dnndatasets.audition.natural_sounds_165 import (
    NS165_SUPERCATEGORIES,
    NaturalSounds165Downloader,
    NaturalSounds165SubsetConfig,
)
from dnndatasets.base import DownloadConfig

# %%
# The eleven categories
# ---------------------
# The categories the published assignment uses. A name outside this
# list is refused.

print("Published categories:")
for category in NS165_SUPERCATEGORIES:
    print(f"  {category}")

# %%
# Download two categories
# -----------------------
# Speech and music, the two the paper's main result turns on. The set's
# directory name counts the supercategories selected as ``super-2``.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

config = DownloadConfig(
    data_dir=Path(
        tempfile.mkdtemp(prefix="ns165-", dir=example_root)
    ),
    # The archive is cached here and fetched only once.
    cache_dir=example_root / "ns165-cache",
    subset_config=NaturalSounds165SubsetConfig(
        supercategories=["EngSpeech", "Music"],
    ),
    show_progress=False,
)

result = NaturalSounds165Downloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])
print(f"\nDownloaded {result['num_samples']} stimuli")

# %%
# Written events
# --------------
# The events file has one row per stimulus, with the category the
# published assignment gives it. The set has no splits, so you read its
# one events file, ``events_all.tsv``, as the split ``all``.

events = load_events(dataset_dir)

print(f"\nColumns: {list(events.columns)}")
print("\nPer category:")
for category, count in events["supercategory"].value_counts().items():
    print(f"  {category}: {count} stimuli")

# %%
# Stimuli
# -------
# Each stimulus is a two-second clip at a single sample rate, ready to
# use as a stimulus sequence without further processing.

print(f"\nSample rates: {sorted(events['sample_rate'].unique().tolist())}")
print(f"Durations (s): {sorted(events['duration_s'].unique().tolist())}")
print("\nFirst few stimuli:")
for _, row in events.head(5).iterrows():
    print(f"  {row['supercategory']:10s} {row['stim_id']}")
