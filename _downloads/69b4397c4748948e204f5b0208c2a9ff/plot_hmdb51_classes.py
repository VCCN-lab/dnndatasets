"""
HMDB51: class subset by byte range
==================================

This example draws three HMDB51 classes at two clips each, measures
the size of the transfer, and builds a second set of the same
classes that shares no clip with the first. Use it when you need a
few action classes without fetching the whole archive.

HMDB51 holds 6,766 clips of 51 human actions, collected from films and
public video archives. Its publisher distributes it as RAR archives.
The Hugging Face mirror this package reads holds it as a single zip of
AVI clips in one directory per class. The package reads the archive's
directory first and fetches only the selected clips by byte range, so
a few classes cost only their own clips of the 2.1 GB archive.

You read the written set back with :func:`~dnndatasets.load_events`
and :func:`~dnndatasets.load_dataset_info`, and take the clip sizes
from the set's ``checksums.tsv`` with
:func:`~dnndatasets.read_manifest`. The second set is read at the
mirror revision the first one recorded.
"""

# %%
# Imports
# -------
import os
import tempfile
from pathlib import Path

from dnndatasets.api import load_dataset_info, load_events, read_manifest
from dnndatasets.base import DownloadConfig
from dnndatasets.video.hmdb51 import Hmdb51Downloader, Hmdb51SubsetConfig

# %%
# Draw the classes
# ----------------
# ``num_classes=3`` draws three of the 51 classes under the seed, and
# ``clips_per_class=2`` draws two clips of each. The seed defaults to
# 42; it is given here to keep the selection visible in the code.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

config = DownloadConfig(
    data_dir=Path(tempfile.mkdtemp(prefix="hmdb51-", dir=example_root)),
    subset_config=Hmdb51SubsetConfig(
        num_classes=3,
        clips_per_class=2,
        random_seed=42,
    ),
    show_progress=False,
    verbose=False,
)

result = Hmdb51Downloader(config=config).download()
first = Path(result["dataset_dir"])

print(f"Set: {first.name}")
print(f"Classes drawn: {result['classes']}")
print(f"Clips: {result['num_clips']}")

# %%
# Written clips
# -------------
# Clips land under ``stimuli/all/<class>/``, with one events file,
# ``events_all.tsv``. The official train/test splits are published
# separately and are not retrieved, so every clip is in the split
# ``all``. ``label`` numbers the drawn classes from 0 in sorted order,
# and ``source_ref`` is the clip's path inside the archive.

events = load_events(first)

print(f"Columns: {list(events.columns)}")
for name, group in events.groupby("class_name"):
    print(f"  {name:12s} label {group['label'].iloc[0]}, "
          f"{len(group)} clips")
print(f"First source_ref: {events['source_ref'].iloc[0]}")

# %%
# Transfer size
# -------------
# Only the selected clips were fetched. The manifest records the size
# of every file in the set, keyed by its path in the set. That path is
# the ``stim_file`` of each events row.

manifest = read_manifest(first)
sizes = [manifest[path].size for path in events["stim_file"]]
print(f"Clips on disk: {len(sizes)}, "
      f"{sum(sizes) / 1e6:.1f} MB of the 2.1 GB archive")

# %%
# Recorded revision
# -----------------
# The mirror is read at one commit, resolved when the download starts.
# ``dataset_description.json`` records it as ``SourceVersion``. A
# ``source_ref`` is a path inside the archive at that commit.

record = load_dataset_info(first).metadata["SourceVersion"]
print(f"Repository: {record['RepoId']}")
print(f"Revision: {record['Revision'][:12]}")

# %%
# Build a second set without shared clips
# ---------------------------------------
# The same three classes, read at the recorded revision with
# ``DownloadConfig(revision=...)``. ``exclude_items_from`` names the
# first set: its clips are dropped before each class's two are drawn,
# so the second set holds two other clips of every class.

second_config = DownloadConfig(
    data_dir=Path(tempfile.mkdtemp(prefix="hmdb51-", dir=example_root)),
    revision=record["Revision"],
    subset_config=Hmdb51SubsetConfig(
        classes=result["classes"],
        clips_per_class=2,
        random_seed=42,
        exclude_items_from=str(first),
    ),
    show_progress=False,
    verbose=False,
)

second = Path(Hmdb51Downloader(config=second_config).download()["dataset_dir"])
second_events = load_events(second)

shared = set(events["source_ref"]) & set(second_events["source_ref"])
print(f"Second set: {second.name}, {len(second_events)} clips")
print(f"Clips shared with the first set: {len(shared)}")
