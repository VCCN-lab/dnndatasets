"""Checking that a set holds the stimuli its events name.

A download writes an events row for every stimulus it wrote, so the
two agree when nothing goes wrong. A second build that clears the
directory a first is still writing into leaves the first appending rows
for images that are no longer there. Such a set still verifies, because
:func:`checksums.verify_manifest` reads the files that exist and cannot
see a row with no file.

A reader following those rows finds nothing at some of them, or reads
the set as the number of rows and silently gets fewer stimuli.

The events rows also name each stimulus's category, in
:data:`CATEGORY_COLUMN`; :func:`set_categories` reports the categories
of a set with the directory their stimuli are in.
"""

import csv
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

#: What an events row calls the stimulus it describes.
COLUMN = "stim_file"

#: What an events row of a set of segment references, which holds no
#: stimulus files, calls the segment it describes.
SEGMENT_COLUMN = "source_ref"

#: What a split's events file is called.
PATTERN = "events_*.tsv"

#: What the events file of a set written without splits is called.
COMBINED = "events.tsv"

#: What an events row calls the category of its stimulus, in every
#: dataset; the events sidecar names what the source calls it.
CATEGORY_COLUMN = "category"

#: What separates the categories of a stimulus that has several.
CATEGORY_SEPARATOR = ";"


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


def set_categories(dataset_dir: Any) -> List[Dict[str, Any]]:
    """The categories a set holds, read from its events rows.

    Each category is reported with the directory its stimuli are in
    below ``stimuli/``, without the split directory a set with splits
    writes first, and with how many stimuli it has there. A stimulus
    with several categories counts for each, and a stimulus named by
    several events files counts once. A set of segment references,
    whose rows name no stimulus file, counts each segment by its
    :data:`SEGMENT_COLUMN` under an empty directory.

    Parameters
    ----------
    dataset_dir : str or Path
        Root of the set.

    Returns
    -------
    list of dict
        ``category``, ``directory`` (empty for stimuli kept directly in
        ``stimuli/``) and ``stimuli``, sorted by category and
        directory; empty for a set without events files.

    Raises
    ------
    ValueError
        If an events file has no :data:`CATEGORY_COLUMN`, as in a set
        written before every dataset recorded its categories there, or
        neither :data:`COLUMN` nor :data:`SEGMENT_COLUMN`.
    """
    stimuli: Dict[Tuple[str, str], set] = {}
    for events in events_files(dataset_dir):
        for name, directory, categories in _category_rows(events):
            for category in categories:
                key = (category, directory)
                stimuli.setdefault(key, set()).add(name)
    return [
        {"category": category, "directory": directory, "stimuli": len(files)}
        for (category, directory), files in sorted(stimuli.items())
    ]


def _category_rows(events: Path) -> List[Tuple[str, str, List[str]]]:
    """Each row's stimulus or segment, directory and categories,
    refusing a file without :data:`CATEGORY_COLUMN`."""
    split = _split_of(events)
    with open(events, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        columns = reader.fieldnames or []
        if CATEGORY_COLUMN not in columns:
            raise ValueError(
                f"The {CATEGORY_COLUMN!r} column is missing from "
                f"{events.name} in {events.parent}; the set was written "
                f"before every dataset recorded its categories there."
            )
        column = _name_column(events, columns)
        return [
            (
                row[column],
                _row_directory(row[column], column, split),
                _categories_of(row[CATEGORY_COLUMN]),
            )
            for row in reader
        ]


def _name_column(events: Path, columns: List[str]) -> str:
    """The column naming each row's stimulus, or its segment in a set
    of segment references."""
    for column in (COLUMN, SEGMENT_COLUMN):
        if column in columns:
            return column
    raise ValueError(
        f"Neither {COLUMN!r} nor {SEGMENT_COLUMN!r} is a column of "
        f"{events.name} in {events.parent}; each row has to name its "
        f"stimulus or its segment."
    )


def _row_directory(name: str, column: str, split: Optional[str]) -> str:
    """The category directory of a stimulus; empty for a segment."""
    if column != COLUMN:
        return ""
    return _category_directory(name, split)


def _categories_of(value: str) -> List[str]:
    """The categories an events value names, without empty ones."""
    return [name for name in value.split(CATEGORY_SEPARATOR) if name]


def _split_of(events: Path) -> Optional[str]:
    """The split an events file names, or None for ``events.tsv``."""
    prefix = "events_"
    if not events.stem.startswith(prefix):
        return None
    return events.stem[len(prefix) :]


def _category_directory(stim_file: str, split: Optional[str]) -> str:
    """The directory of a stimulus below ``stimuli/`` and its split."""
    folders = list(PurePosixPath(stim_file).parts[:-1])
    if folders and folders[0] == "stimuli":
        folders = folders[1:]
    if folders and folders[0] == split:
        folders = folders[1:]
    return "/".join(folders)
