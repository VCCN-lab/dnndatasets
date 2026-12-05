"""
VGGSound: index rows
====================

This example downloads a small selection of the VGGSound test split
and reads the set back. The set lists YouTube segments with their
labels; you fetch the audio yourself.

VGGSound covers 199,467 ten-second excerpts from YouTube, labeled with
310 audio event classes. Its authors publish an index,
``vggsound.csv``, and no audio. Their terms grant CC BY 4.0 over the
index and add that the copyright remains with the original owners of
the video. You select segments with
:class:`~dnndatasets.api.VggsoundSubsetConfig` and read the set back with
:func:`~dnndatasets.api.dataset_tree`,
:func:`~dnndatasets.audition.vggsound.parse_vggsound_csv` and
:func:`~dnndatasets.api.load_events`.
"""

import os
import tempfile
from pathlib import Path

import pandas as pd

from dnndatasets.api import (
    DownloadConfig,
    VggsoundDownloader,
    VggsoundSubsetConfig,
    dataset_tree,
    load_events,
)
from dnndatasets.audition.vggsound import parse_vggsound_csv

# %%
# Subset
# ------
# You ask for three segments each of five classes from the test split.
# The seed decides which five classes.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

data_dir = Path(tempfile.mkdtemp(prefix="vggsound-", dir=example_root))

subset_config = VggsoundSubsetConfig(
    splits=["test"],
    num_categories=5,
    files_per_category=3,
    random_seed=42,
)

config = DownloadConfig(
    data_dir=data_dir,
    subset_config=subset_config,
    show_progress=False,
)

# %%
# Download
# --------
# The whole index, about 8 MB, is fetched from the authors'
# repository, and the segments are selected from it.

result = VggsoundDownloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])

print(f"Set: {dataset_dir.name}")
print(f"Segments listed: {result['num_segments']}")
print(f"Splits: {result['splits']}")

# %%
# Source data
# -----------
# The published index is stored with the set under
# ``sourcedata/vggsound/``, next to its license and a note of where and
# when it was fetched. The set has no ``stimuli/`` directory: the audio
# stays on YouTube.
# :func:`~dnndatasets.audition.vggsound.parse_vggsound_csv` reads the
# index into one row per segment, with its YouTube identifier, start
# second, class and split. Labels such as
# ``female speech, woman speaking`` contain commas, so the index is read
# with a CSV reader.

print(dataset_tree(dataset_dir))

index = parse_vggsound_csv(
    dataset_dir / "sourcedata" / "vggsound" / "vggsound.csv"
)
videos = {row.video_id for row in index}
print(f"\nIndex rows: {len(index)}")
print(f"Distinct videos: {len(videos)}")
print(f"Classes: {len({row.label for row in index})}")

# %%
# Row key
# -------
# One video can contribute several segments, so the index has more
# rows than videos. The identifier and the start second together key a
# row and keep those segments apart.

keys = {row.key for row in index}
per_video = pd.Series([row.video_id for row in index]).value_counts()
print(f"Distinct (identifier, start) keys: {len(keys)}")
print(f"Videos contributing more than one segment: {(per_video > 1).sum()}")

# %%
# Events file
# -----------
# The events file lists each selected segment with its start and end
# second, its class and its split. ``source_ref`` joins the identifier
# and the segment's start and end as ``<video_id>@<start>-<end>``, so
# each row of the set names one segment of the index.

events = load_events(dataset_dir, split="test")

print(f"Events columns: {list(events.columns)}")
for category, count in events["category"].value_counts().sort_index().items():
    print(f"  {category}: {count} segments")

print()
print(
    events[["category", "start_seconds", "end_seconds", "split"]]
    .head(3)
    .to_string(index=False)
)
