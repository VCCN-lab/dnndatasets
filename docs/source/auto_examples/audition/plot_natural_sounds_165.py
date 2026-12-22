"""
Natural-Sounds-165: published categories
========================================

This example lists the published categories of Natural-Sounds-165,
downloads two of them and reads the clips back.

Natural-Sounds-165 holds the 165 natural sounds of Norman-Haignere et
al. (2015). Listeners assigned each sound to one of eleven categories.
The archive is one flat directory, and the assignment is published
separately and fetched with it. The whole stimulus set is about 50 MB.
You select categories with
:class:`~dnndatasets.api.NaturalSounds165SubsetConfig` and read the clips
with :func:`~dnndatasets.api.load_events`.
"""

import os
import tempfile
from pathlib import Path

from dnndatasets.api import (
    DownloadConfig,
    NaturalSounds165Downloader,
    NaturalSounds165SubsetConfig,
    load_events,
)
from dnndatasets.audition.natural_sounds_165 import NS165_SUPERCATEGORIES

# %%
# Published categories
# --------------------
# The eleven categories of the published assignment. A name outside
# this list raises an error.

print("Published categories:")
for category in NS165_SUPERCATEGORIES:
    print(f"  {category}")

# %%
# Download
# --------
# You select ``EngSpeech`` and ``Music``. The directory name counts the
# selected supercategories as ``super-2``.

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
# Events file
# -----------
# The events file has one row per stimulus, with its category from the
# published assignment in ``category``. The set has no splits, so you
# read its one events file, ``events_all.tsv``, as the split ``all``.

events = load_events(dataset_dir)

print(f"\nColumns: {list(events.columns)}")
print("\nPer category:")
for category, count in events["category"].value_counts().items():
    print(f"  {category}: {count} stimuli")

# %%
# Stimuli
# -------
# Each stimulus is a two-second clip, and all share one sample rate.

print(f"\nSample rates: {sorted(events['sample_rate'].unique().tolist())}")
print(f"Durations (s): {sorted(events['duration_s'].unique().tolist())}")
print("\nFirst few stimuli:")
for _, row in events.head(5).iterrows():
    print(f"  {row['category']:10s} {row['stim_id']}")
