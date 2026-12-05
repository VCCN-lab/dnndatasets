"""Excluding the individual items another stimulus set already holds.

Two sibling sets drawn from one source overlap by chance. Excluding a
previous set's *classes* is a different request, served by
``exclude_existing_dataset``; this excludes its items, named by the
``source_ref`` every events row carries, and read out of that set's own
events files.

:func:`excluded_refs` reads them. :func:`excluded_positions` turns the
ones belonging to a split into the positions a Hub-backed download
draws from, there being no filenames in a streamed split.
"""

import csv
import json
import warnings
from pathlib import Path
from typing import Any, Iterable, Optional, Set

from dnndatasets.events import events_files

COLUMN = "source_ref"


def _recorded_revision(dataset_dir: Path) -> Optional[str]:
    """The source revision a stimulus set recorded, if it recorded one."""
    description = dataset_dir / "dataset_description.json"
    if not description.is_file():
        return None
    recorded = json.loads(description.read_text())
    return (recorded.get("SourceVersion") or {}).get("Revision")


def _report_a_different_revision(
    dataset_dir: Path,
    revision: Optional[str],
) -> None:
    """Report a previous set built from another revision.

    ``source_ref`` is a position for a Hub-backed source, and a
    position means nothing against a repository that has moved: the
    same reference may name a different item. A set that recorded no
    revision was fetched from a publisher, where a filename does not
    move that way, so nothing is reported.
    """
    recorded = _recorded_revision(dataset_dir)
    if not recorded or not revision or recorded == revision:
        return
    warnings.warn(
        f"{dataset_dir} was built from revision {recorded}, and this "
        f"download reads {revision}. Its item references may not name "
        f"the same items.",
        stacklevel=3,
    )


def _is_several(named: Any) -> bool:
    """Whether a caller named more than one stimulus set.

    A path is iterable and a string is a sequence, so neither counts:
    only a list or tuple of names does.
    """
    return isinstance(named, (list, tuple))


def excluded_refs(
    dataset_dir: Any,
    revision: Optional[str] = None,
) -> Set[str]:
    """The source references previous stimulus sets hold.

    Parameters
    ----------
    dataset_dir : path-like or sequence of path-like
        A stimulus set written by this package, or several of them. A
        set spanning two conditions is drawn against both of their
        training sets, which one name cannot express.
    revision : str, optional
        The source revision this download reads, compared with the one
        the previous set recorded.

    Returns
    -------
    set of str
        Every ``source_ref`` in the set's events files, across all of
        its splits.

    Raises
    ------
    ValueError
        If the directory holds no events files, so that a caller who
        named the wrong one is told.
    """
    if _is_several(dataset_dir):
        gathered: Set[str] = set()
        for named in dataset_dir:
            gathered |= excluded_refs(named, revision)
        return gathered

    root = Path(dataset_dir)
    events = events_files(root)
    if not events:
        raise ValueError(
            f"{root} holds no events files, so the items it contains "
            f"cannot be read. Name a stimulus set written by this "
            f"package."
        )

    _report_a_different_revision(root, revision)

    refs: Set[str] = set()
    for path in events:
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                ref = row.get(COLUMN)
                if ref:
                    refs.add(ref)
    return refs


def excluded_positions(refs: Iterable[str], split: str) -> Set[int]:
    """The positions of ``refs`` that belong to one split.

    A Hub-backed source publishes no filenames, so its references read
    ``<split>:<position>``. A reference naming another split is not
    this split's to exclude.
    """
    prefix = f"{split}:"
    return {
        int(ref[len(prefix) :])
        for ref in refs
        if ref.startswith(prefix) and ref[len(prefix) :].isdigit()
    }
