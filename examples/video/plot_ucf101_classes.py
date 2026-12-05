"""
UCF101: class subset by byte range
==================================

This example downloads two clips each of four UCF101 classes and
measures the transfer.

UCF101 has 13,320 clips of 101 human actions. The package reads it
from a 7 GB zip on the Hugging Face Hub and fetches only the clips you
select, by byte range: a few megabytes here. You read the set back with
:func:`~dnndatasets.api.load_events`, and take the clip sizes from the
set's manifest, ``checksums.tsv``, with
:func:`~dnndatasets.api.read_manifest`.
"""

import os
import tempfile
from pathlib import Path

from dnndatasets.api import (
    DownloadConfig,
    Ucf101Downloader,
    Ucf101SubsetConfig,
    load_events,
    read_manifest,
)

# %%
# Subset
# ------
# Name the classes as the archive spells its directories, and the
# number of clips per class. Where a class holds more clips than you
# ask for, ``random_seed`` fixes which ones you get.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

config = DownloadConfig(
    data_dir=Path(
        tempfile.mkdtemp(prefix="ucf101-", dir=example_root)
    ),
    subset_config=Ucf101SubsetConfig(
        classes=["Basketball", "SoccerJuggling", "PlayingGuitar",
                 "PlayingPiano"],
        clips_per_class=2,
        random_seed=42,
    ),
    show_progress=False,
)

result = Ucf101Downloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])
print(f"Downloaded {result['num_clips']} clips "
      f"across {result['num_classes']} classes")

# %%
# Events file
# -----------
# The clips are written under ``stimuli/all/<class>/`` and listed in
# one events file. UCF101's official train/test splits are published
# separately and are not retrieved, so every clip is in the split
# ``all``. ``label`` numbers the selected classes from 0 in sorted
# order.

events = load_events(dataset_dir)

print(f"\nColumns: {list(events.columns)}")
for label, group in events.groupby("class_name"):
    print(f"  {label:16s} label {group['label'].iloc[0]}, "
          f"{len(group)} clips")

# %%
# Transfer size
# -------------
# Only the clips you selected are fetched, so their combined size is
# the size of the download. The manifest holds the size of every file
# in the set, keyed by the path the events file gives as ``stim_file``.

manifest = read_manifest(dataset_dir)
sizes = [manifest[path].size for path in events["stim_file"]]
print(f"\nClips on disk: {len(sizes)}")
print(f"Total: {sum(sizes) / 1e6:.1f} MB")
print(f"Largest: {max(sizes) / 1e6:.1f} MB")
