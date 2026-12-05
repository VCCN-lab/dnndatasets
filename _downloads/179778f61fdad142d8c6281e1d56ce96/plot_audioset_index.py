"""
AudioSet: labeled segments without audio
========================================

This example downloads the AudioSet ``eval`` index and lists three
segments for each of three classes. Use it when you want AudioSet
labels for your own pipeline; you obtain the audio yourself.

AudioSet labels ten-second YouTube segments with 527 sound classes
from the AudioSet ontology. Google publishes it as a segment CSV per
split, a class vocabulary, the ontology and VGGish embeddings. Google
publishes no audio: the clips stay on YouTube, and their copyright
stays with the people who uploaded them.

A download therefore writes labels, not audio. It copies the published
index under ``sourcedata/audioset/`` with its licenses and a record of
where it was fetched, and lists the selected segments in one events
file per split. Getting the audio from YouTube, under YouTube's terms,
is your own step.

You read the set back with :func:`~dnndatasets.dataset_tree`, the
package's own parsers and :func:`~dnndatasets.load_events`. The output
shows a set with no ``stimuli/`` directory, segments carrying several
labels each, and how those labels count towards the per-class number.
"""

# %%
# Imports
# -------
import os
import tempfile
from pathlib import Path

from dnndatasets.api import dataset_tree, load_events
from dnndatasets.audition.audioset import (
    AudioSetDownloader,
    AudioSetSubsetConfig,
    parse_class_labels,
    parse_segments_csv,
    published_segment_count,
)
from dnndatasets.base import DownloadConfig

# %%
# Choose the classes
# ------------------
# Name classes by their ontology identifier, as the vocabulary spells
# them: ``/m/09x0r`` is Speech, ``/m/04rlf`` Music and ``/m/0bt9lr``
# Dog. ``files_per_category=3`` lists at most three segments for each.
# ``eval`` is the default split and the smallest; ``unbalanced_train``
# alone is a 101 MB CSV of about two million rows.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

requested = ["/m/09x0r", "/m/04rlf", "/m/0bt9lr"]

config = DownloadConfig(
    data_dir=Path(tempfile.mkdtemp(prefix="audioset-", dir=example_root)),
    subset_config=AudioSetSubsetConfig(
        splits=["eval"],
        categories=requested,
        files_per_category=3,
    ),
    show_progress=False,
    verbose=False,
)

# %%
# Download
# --------
# The split's segment CSV, the class vocabulary and the ontology are
# fetched whole, and the segments are selected from them.
# ``num_segments`` counts the segments listed. ``num_stimuli`` counts
# the rows of the events files, as it does for every dataset; here each
# row is a segment.

result = AudioSetDownloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])

print(f"Set: {dataset_dir.name}")
print(f"Segments listed: {result['num_segments']}")
print(f"num_stimuli: {result['num_stimuli']}")
print(f"Splits: {result['splits']}")

# %%
# Written set
# -----------
# There is no ``stimuli/`` directory. The published files sit under
# ``sourcedata/audioset/``, next to ``LICENSE`` and ``README.txt``.
# ``LICENSE`` names the two licenses that apply: CC BY 4.0 for the
# segments and the vocabulary, CC BY-SA 4.0 for the ontology.
# ``README.txt`` records where and when the files were fetched.

print(dataset_tree(dataset_dir))

# %%
# Published index
# ---------------
# Each segment CSV states its own coverage in a comment line. Where that
# figure disagrees with the dataset page, the package goes by the CSV.
# The vocabulary maps every class identifier to its display name.

source = dataset_dir / "sourcedata" / "audioset"
segments = parse_segments_csv(source / "eval_segments.csv")
names = parse_class_labels(source / "class_labels_indices.csv")

print(f"Segments stated in the CSV: "
      f"{published_segment_count(source / 'eval_segments.csv')}")
print(f"Segment rows read: {len(segments)}")
print(f"Classes in the vocabulary: {len(names)}")
for mid in requested:
    print(f"  {mid}: {names[mid]}")

# %%
# Events file
# -----------
# One row per segment: the YouTube identifier, the start and end
# second, and every class the segment carries. ``category`` holds the
# display names and ``label_ids`` the identifiers, in the same order.
# Both are separated by ``;``, since a display name may contain a
# comma. ``source_ref`` names the segment as
# ``<video_id>@<start>-<end>``.

events = load_events(dataset_dir, split="eval")

print(f"Columns: {list(events.columns)}")
print(f"Rows: {len(events)}")
print(
    events[["source_ref", "category"]].head(3).to_string(index=False)
)

# %%
# Labels per segment
# ------------------
# A kept segment keeps its whole label set, so the rows carry more
# classes than the three you requested. The count below is the number
# of labels on each listed segment.

labels_per_row = events["label_ids"].str.split(";").str.len()
print(labels_per_row.value_counts().sort_index().to_string())

# %%
# Per-class counts
# ----------------
# A segment counts towards each requested class it carries. Once any of
# its requested classes has its three, the segment is skipped. A
# segment labeled Speech and Music therefore uses one place of each,
# and a class can end with fewer than three. The other classes on a
# kept segment are neither counted nor capped.

for mid in requested:
    carrying = [mid in ids.split(";") for ids in events["label_ids"]]
    print(f"  {names[mid]}: {sum(carrying)} segments")
