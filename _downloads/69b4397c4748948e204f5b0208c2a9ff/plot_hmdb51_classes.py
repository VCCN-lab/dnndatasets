"""
HMDB51: class subset by byte range
==================================

This example downloads two clips each of three HMDB51 classes and
measures the transfer. It then builds a second set of the same classes
that shares no clip with the first.

HMDB51 has 6,766 clips of 51 human actions, collected from films and
public video archives. The package reads it from a 2.1 GB zip on the
Hugging Face Hub and fetches only the clips you select, by byte range.
You read the set back with :func:`~dnndatasets.api.load_events` and
:func:`~dnndatasets.api.load_dataset_info`, and take the clip sizes from
``checksums.tsv`` with :func:`~dnndatasets.api.read_manifest`.
"""

import os
import tempfile
from pathlib import Path

from dnndatasets.api import (
    DownloadConfig,
    Hmdb51Downloader,
    Hmdb51SubsetConfig,
    load_dataset_info,
    load_events,
    read_manifest,
)

# %%
# Subset
# ------
# ``num_classes=3`` draws three of the 51 classes, and
# ``clips_per_class=2`` draws two clips of each. ``random_seed`` fixes
# which ones you get; it defaults to 42.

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
# Events file
# -----------
# The clips are written under ``stimuli/all/<class>/`` and listed in
# one events file, ``events_all.tsv``. HMDB51's official train/test
# splits are published separately and are not retrieved, so every clip
# is in the split ``all``. ``label`` numbers the drawn classes from 0
# in sorted order, and ``source_ref`` is the clip's path inside the
# archive.

events = load_events(first)

print(f"Columns: {list(events.columns)}")
for name, group in events.groupby("class_name"):
    print(f"  {name:12s} label {group['label'].iloc[0]}, "
          f"{len(group)} clips")
print(f"First source_ref: {events['source_ref'].iloc[0]}")

# %%
# Transfer size
# -------------
# Only the clips you selected are fetched. The manifest holds the size
# of every file in the set, keyed by the path the events file gives as
# ``stim_file``.

manifest = read_manifest(first)
sizes = [manifest[path].size for path in events["stim_file"]]
print(f"Clips on disk: {len(sizes)}, "
      f"{sum(sizes) / 1e6:.1f} MB of the 2.1 GB archive")

# %%
# Recorded revision
# -----------------
# The download reads the Hub repository at one commit, resolved when it
# starts, and ``dataset_description.json`` records that commit as
# ``SourceVersion``. Each ``source_ref`` is a path inside the archive at
# this commit.

record = load_dataset_info(first).metadata["SourceVersion"]
print(f"Repository: {record['RepoId']}")
print(f"Revision: {record['Revision'][:12]}")

# %%
# Second set without shared clips
# -------------------------------
# Ask for the same three classes and pass the recorded revision as
# ``DownloadConfig(revision=...)``. ``exclude_items_from`` names the
# first set. Its clips are left out before the two clips of each class
# are drawn, so the second set holds two other clips of every class.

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
