"""
UCF101: class subset by byte range
==================================

This example downloads four UCF101 classes at two clips each and
measures the size of the transfer. Use it when you need a few
action classes without fetching the whole archive.

UCF101's publisher distributes it as a RAR archive. The Hugging Face
mirror this package reads holds it as a single zip of 13,320 clips in
101 class directories. Downloading all of it to use four classes
wastes 7 GB. The package reads the archive's directory first and
fetches only the selected clips by byte range, a few megabytes here.

You read the written set back with :func:`~dnndatasets.load_events`,
and take the clip sizes from the set's own manifest, ``checksums.tsv``,
with :func:`~dnndatasets.read_manifest`.
"""

# %%
# Imports
# -------
import os
import tempfile
from pathlib import Path

from dnndatasets.api import load_events, read_manifest
from dnndatasets.base import DownloadConfig
from dnndatasets.video.ucf101 import Ucf101Downloader, Ucf101SubsetConfig

# %%
# Choose the classes
# ------------------
# Four actions a model might confuse in pairs: two involve a ball, two
# an instrument. Name the classes as the archive spells its
# directories. Where a class holds more clips than you ask for, the
# seed chooses which.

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
# Written clips
# -------------
# Clips land under ``stimuli/all/<class>/``, with one events file
# describing them. The official train/test splits are published
# separately and are not retrieved, so every clip is in one split,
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
# Only the selected clips were fetched. Their combined size is the
# cost of the download, against 7 GB for the archive. The manifest
# records the size of every file in the set, keyed by its path in the
# set. That path is the ``stim_file`` each events row names.

manifest = read_manifest(dataset_dir)
sizes = [manifest[path].size for path in events["stim_file"]]
print(f"\nClips on disk: {len(sizes)}")
print(f"Total: {sum(sizes) / 1e6:.1f} MB")
print(f"Largest: {max(sizes) / 1e6:.1f} MB")
