"""
AudioSet: labeled segments without audio
========================================

This example downloads the AudioSet ``eval`` index and lists three
segments for each of three classes. The set holds labels, not audio;
you obtain the audio from YouTube yourself, under YouTube's terms.

AudioSet labels ten-second YouTube segments with 527 sound classes
from the AudioSet ontology. Google publishes a segment CSV per split,
a class vocabulary, the ontology and VGGish embeddings, and no audio:
the clips stay on YouTube, and their copyright stays with the people
who uploaded them. You select classes with
:class:`~dnndatasets.api.AudioSetSubsetConfig` and read the set back with
:func:`~dnndatasets.api.dataset_tree`, ``parse_segments_csv``,
``parse_class_labels`` and :func:`~dnndatasets.api.load_events`.
"""

import os
import tempfile
from pathlib import Path

from dnndatasets.api import (
    AudioSetDownloader,
    AudioSetSubsetConfig,
    DownloadConfig,
    dataset_tree,
    load_events,
)
from dnndatasets.audition.audioset import (
    parse_class_labels,
    parse_segments_csv,
    published_segment_count,
)

# %%
# Classes
# -------
# You name classes by their ontology identifier, as the vocabulary spells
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
# ``num_segments`` counts the segments listed, and ``num_stimuli``
# counts the rows of the events files, as for every dataset. Here each
# row is a segment.

result = AudioSetDownloader(config=config).download()
dataset_dir = Path(result["dataset_dir"])

print(f"Set: {dataset_dir.name}")
print(f"Segments listed: {result['num_segments']}")
print(f"num_stimuli: {result['num_stimuli']}")
print(f"Splits: {result['splits']}")

# %%
# Set layout
# ----------
# The set has no ``stimuli/`` directory. The published files sit under
# ``sourcedata/audioset/``, next to ``LICENSE`` and ``README.txt``.
# ``LICENSE`` names the two licenses that apply: CC BY 4.0 for the
# segments and the vocabulary, CC BY-SA 4.0 for the ontology.
# ``README.txt`` records where and when the files were fetched.

print(dataset_tree(dataset_dir))

# %%
# Published index
# ---------------
# Each segment CSV states its own coverage in a comment line, and
# dnndatasets goes by that figure where it disagrees with the dataset
# page. The vocabulary maps every class identifier to its display name.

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
# display names and ``label_ids`` the identifiers, in the same order,
# both separated by ``;`` since a display name may contain a comma.
# ``source_ref`` names the segment as ``<video_id>@<start>-<end>``.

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
# classes than the three you requested. Below is the number of labels
# on each listed segment.

labels_per_row = events["label_ids"].str.split(";").str.len()
print(labels_per_row.value_counts().sort_index().to_string())

# %%
# Segments per class
# ------------------
# A segment counts towards each requested class it carries, and is
# skipped once any of its requested classes has its three. A segment
# labeled Speech and Music uses one place of each, so a class can end
# with fewer than three. The other classes on a kept segment are
# neither counted nor capped.

for mid in requested:
    carrying = [mid in ids.split(";") for ids in events["label_ids"]]
    print(f"  {names[mid]}: {sum(carrying)} segments")
