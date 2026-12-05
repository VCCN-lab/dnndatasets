"""
VGGSound: index rows
====================

This example downloads a small selection of the VGGSound test split
and reads the written set back. Use it when you want VGGSound labels
for your own pipeline; you fetch the audio yourself.

VGGSound covers 199,467 ten-second excerpts from YouTube, labeled with
310 audio event classes. Its authors publish ``vggsound.csv`` and no
audio: each row names a YouTube identifier, the start second of the
segment, its class, and the split it belongs to. Their terms grant
CC BY 4.0 over that index and add that the copyright remains with the
original owners of the video.

A download therefore writes the index under ``sourcedata/vggsound/``
with its license and provenance, and lists the selected segments in
events files. Fetching the clips from YouTube is your own step. The
index is about 8 MB.

You read the set back with :func:`~dnndatasets.dataset_tree`, the
package's own parser and :func:`~dnndatasets.load_events`. The output
shows a set with no ``stimuli/`` directory, an index with more rows
than videos, and one events row per selected segment.
"""

# %%
# Imports
# -------
import os
import tempfile
from pathlib import Path

import pandas as pd

from dnndatasets.api import dataset_tree, load_events
from dnndatasets.audition.vggsound import (
    VggsoundDownloader,
    VggsoundSubsetConfig,
    parse_vggsound_csv,
)
from dnndatasets.base import DownloadConfig

# %%
# A slice of the test split
# -------------------------
# Five classes at three segments each is enough to check a pipeline end
# to end. The seed decides which five classes.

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
# The whole index is fetched from the authors' repository, and the
# segments are selected from it.

result = VggsoundDownloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])

print(f"Set: {dataset_dir.name}")
print(f"Segments listed: {result['num_segments']}")
print(f"Splits: {result['splits']}")

# %%
# Source data
# -----------
# The published index travels with the set under
# ``sourcedata/vggsound/``, next to its license and a note of where and
# when it was fetched. The set holds no ``stimuli/``: the audio stays on
# YouTube. :func:`~dnndatasets.audition.vggsound.parse_vggsound_csv`
# reads the index into one row per segment.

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
# The index has more rows than videos, since one video can contribute
# several segments. A row is keyed by identifier and start second
# together, which keeps those segments apart.

keys = {row.key for row in index}
per_video = pd.Series([row.video_id for row in index]).value_counts()
print(f"Distinct (identifier, start) keys: {len(keys)}")
print(f"Videos contributing more than one segment: {(per_video > 1).sum()}")

# %%
# Written events
# --------------
# The events file lists each selected segment with its start and end
# second, its class and the split it came from. Labels such as
# ``female speech, woman speaking`` contain commas, so the index is read
# with a CSV reader. ``source_ref`` joins the identifier and the
# segment's start and end as ``<video_id>@<start>-<end>``, so each row
# of the set names one segment of the index.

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
