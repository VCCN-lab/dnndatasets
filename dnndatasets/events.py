"""Checking that a set holds the stimuli its events name.

A download writes an events row for every stimulus it wrote, so the
two agree when nothing goes wrong. A second build that clears the
directory a first is still writing into leaves the first appending rows
for images that are no longer there. Such a set still verifies, because
:func:`checksums.verify_manifest` reads the files that exist and cannot
see a row with no file.

A reader following those rows finds nothing at some of them, or reads
the set as the number of rows and silently gets fewer stimuli.
"""

import csv
from pathlib import Path
from typing import Any, List, Optional

#: What an events row calls the stimulus it describes.
COLUMN = "stim_file"

#: What a split's events file is called.
PATTERN = "events_*.tsv"

#: What the events file of a set written without splits is called.
COMBINED = "events.tsv"


def events_files(dataset_dir: Any) -> List[Path]:
    """The events files of a set, sorted by name.

    A set records each split in ``events_<split>.tsv``; a set written
    without splits records its stimuli in ``events.tsv``.

    Raises
    ------
    ValueError
        If the set holds both ``events_all.tsv`` and ``events.tsv``,
        which name the same combined split.
    """
    root = Path(dataset_dir)
    found = sorted(root.glob(PATTERN))
    combined = root / COMBINED
    if combined.is_file():
        if (root / "events_all.tsv").is_file():
            raise ValueError(
                f"{root} holds both events_all.tsv and {COMBINED}, which "
                f"name the same combined split; remove one of them."
            )
        found = sorted(found + [combined])
    return found


def absent_stimuli(dataset_dir: Any) -> List[str]:
    """The stimuli this set's events name and do not hold.

    Every split is read: a set holds one events file for each, and a
    reader follows all of them.
    """
    root = Path(dataset_dir)
    missing = []
    for events in events_files(root):
        with open(events, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                named = row.get(COLUMN)
                if named and not (root / named).is_file():
                    missing.append(named)
    return missing


def verify_events(dataset_dir: Any) -> Optional[None]:
    """Refuse a set that does not hold what its events name.

    Raises
    ------
    ValueError
        If any named stimulus is absent, counting them and naming one
        so a reader can look at it.
    """
    root = Path(dataset_dir)
    missing = absent_stimuli(root)
    if not missing:
        return None

    named = sum(
        1
        for events in events_files(root)
        for _ in csv.DictReader(
            open(events, newline="", encoding="utf-8"), delimiter="\t"
        )
    )
    raise ValueError(
        f"{root} names {named} stimuli and holds {named - len(missing)}: "
        f"{len(missing)} of {named} are absent, the first being "
        f"{missing[0]}. The manifest cannot see this, since it reads "
        f"the files that are there."
    )
