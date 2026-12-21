"""The manifest a written stimulus set carries.

A set records where its items came from (the source revision, and
each item's position or filename in that source), and ``verify`` asks
whether the description and an events file are present. Both are
written before the stimuli are complete, so neither answers what the
set holds now.

``checksums.tsv`` answers that: one row per file, with the file's size
and the SHA-256 of its contents, under paths relative to the set so
that a set moved or copied elsewhere still verifies.
:func:`verify_manifest` compares a set against it.
"""

import csv
import hashlib
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Dict, List, NamedTuple

MANIFEST = "checksums.tsv"
COLUMNS = ("path", "bytes", "sha256")

#: Read in pieces, a published archive running to several GB.
CHUNK_SIZE = 1 << 20

#: Entries at a set's top level that version control adds after the
#: manifest is written: DataLad's repository and configuration, and
#: the attributes file routing files to git or git-annex.
VERSION_CONTROL_ENTRIES = frozenset({".git", ".datalad", ".gitattributes"})


class ManifestEntry(NamedTuple):
    """What the manifest records about one file."""

    size: int
    sha256: str


def sha256_of(path: Any, chunk_size: int = CHUNK_SIZE) -> str:
    """Return the SHA-256 of a file's contents, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _files_in(root: Path) -> list:
    """Every file the set holds, leaving aside the manifest itself and
    what version control adds (:data:`VERSION_CONTROL_ENTRIES`)."""
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path != root / MANIFEST
        and path.relative_to(root).parts[0] not in VERSION_CONTROL_ENTRIES
    )


def manifest_rows(dataset_dir: Any) -> Dict[str, ManifestEntry]:
    """Describe every file a set holds, keyed by relative path."""
    root = Path(dataset_dir)
    return {
        path.relative_to(root).as_posix(): ManifestEntry(
            size=path.stat().st_size, sha256=sha256_of(path)
        )
        for path in _files_in(root)
    }


def write_manifest(dataset_dir: Any) -> Path:
    """Write ``checksums.tsv`` for a finished set, and return its path.

    Written last, so that it covers everything else the set carries,
    including the README and the citation material.
    """
    root = Path(dataset_dir)
    target = root / MANIFEST
    with open(target, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(COLUMNS)
        for path, entry in manifest_rows(root).items():
            writer.writerow((path, entry.size, entry.sha256))
    return target


def read_manifest(dataset_dir: Any) -> Dict[str, ManifestEntry]:
    """Read a set's manifest, keyed by relative path.

    Raises
    ------
    ValueError
        If the set carries no manifest, as no set written before the
        manifest existed does.
    """
    root = Path(dataset_dir)
    target = root / MANIFEST
    if not target.is_file():
        raise ValueError(
            f"{root} holds no manifest, so what it should contain is "
            f"not recorded. A set written before {MANIFEST} existed "
            f"carries none."
        )
    with open(target, newline="", encoding="utf-8") as handle:
        return {
            row["path"]: ManifestEntry(
                size=int(row["bytes"]), sha256=row["sha256"]
            )
            for row in csv.DictReader(handle, delimiter="\t")
        }


def verify_manifest(dataset_dir: Any) -> Dict[str, str]:
    """Compare a set against its manifest.

    Returns
    -------
    dict
        Empty when the set is as it was written. Otherwise each path
        that disagrees, against ``"missing"`` where the set no longer
        holds it, ``"changed"`` where its contents differ, and
        ``"unlisted"`` where the set holds a file the manifest does
        not name.
    """
    root = Path(dataset_dir)
    listed = read_manifest(root)
    present = {
        path.relative_to(root).as_posix(): path for path in _files_in(root)
    }

    disagree = {path: "missing" for path in listed if path not in present}
    disagree.update(
        {path: "unlisted" for path in present if path not in listed}
    )
    disagree.update(
        {
            path: "changed"
            for path, entry in listed.items()
            if path in present and sha256_of(present[path]) != entry.sha256
        }
    )
    return dict(sorted(disagree.items()))


def _as_manifest(manifest_or_dir: Any) -> Mapping:
    """Return a manifest as given, or read it from a set directory."""
    if isinstance(manifest_or_dir, Mapping):
        return manifest_or_dir
    return read_manifest(manifest_or_dir)


def compare_manifests(first: Any, second: Any) -> List[str]:
    """Return the paths two manifests disagree on.

    Parameters
    ----------
    first, second : mapping or path
        A manifest as :func:`read_manifest` returns it, keyed by
        relative path, or a set directory whose manifest is read.

    Returns
    -------
    list of str
        Sorted paths whose SHA-256 differs between the two, or that
        only one of them lists. Empty when they agree.

    Raises
    ------
    ValueError
        If a set directory carries no manifest.
    """
    first, second = _as_manifest(first), _as_manifest(second)
    one_sided = set(first) ^ set(second)
    changed = {
        path
        for path in set(first) & set(second)
        if first[path].sha256 != second[path].sha256
    }
    return sorted(one_sided | changed)
