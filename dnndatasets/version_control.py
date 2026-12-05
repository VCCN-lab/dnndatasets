"""Placing a stimulus set under DataLad version control.

A stimulus set that changes without record is no longer the set a paper
describes. Under version control the layout, events files and
description are held in git, where the history shows what was written
and when, and the stimulus files are held in git-annex, which records a
checksum for each without committing its bytes.

What this does not do is make the stimuli retrievable from their
source. The datasets this package reads deliver stimuli inside
archives or through streaming readers, so no per-file source URL
exists to register with ``git annex addurl``; the annex records the
identity of each file, not a way to fetch it again.

DataLad is an optional dependency. Its absence is reported.
"""

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from .provenance import package_version

# Metadata belongs in git so that it can be read out of the history;
# stimulus files belong in the annex, so the repository records their
# checksums and git-annex holds their bytes.
GITATTRIBUTES = """* annex.largefiles=nothing
stimuli/** annex.largefiles=anything
"""


# Directories shared with every other account on the machine.
# DataLad's create walks up from a dataset's parent looking for an
# enclosing repository and initialises what it finds, so a set below
# one of these can turn the shared root into a git repository for
# everyone on the machine. Depth does not help: the walk continues to
# the top.
SHARED_ROOTS = ("/tmp", "/var/tmp", "/dev/shm", "/scratch")


def _reject_shared_directory(dataset_dir: Any) -> None:
    """Refuse a set that sits below a directory shared with others.

    Raises
    ------
    ValueError
        If any of :data:`SHARED_ROOTS` is the directory or one of its
        parents.
    """
    resolved = Path(dataset_dir).expanduser().resolve()
    for root in SHARED_ROOTS:
        shared = Path(root)
        if not (resolved == shared or shared in resolved.parents):
            continue
        raise ValueError(
            f"{resolved} is under {root}, which is shared with every "
            f"other account on this machine. DataLad looks for an "
            f"enclosing repository above a dataset and initialises "
            f"what it finds, so versioning a set here can make {root} "
            f"itself a git repository for everyone. Put the set under "
            f"a directory of your own."
        )


def _datalad_api():
    """Return ``datalad.api``, reporting its absence.

    The check is skipped when the module is already loaded, since
    ``find_spec`` inspects an attribute a loaded module may not carry.
    """
    if (
        sys.modules.get("datalad") is None
        and importlib.util.find_spec("datalad") is None
    ):
        raise ImportError(
            "version_control=True requires datalad, which is not "
            "installed. Install it with `uv sync --extra version-control`; "
            "it also needs the git-annex binary."
        )

    import datalad.api

    return datalad.api


def commit_message(configuration: Optional[Dict[str, Any]] = None) -> str:
    """Describe the stimulus set a commit records.

    The configuration is included so that the history says how the set
    was built, not only that it changed.
    """
    lines = [
        f"Add stimulus set built with dnndatasets {package_version()}",
    ]
    if configuration:
        lines.append("")
        lines.append("Configuration:")
        for key in sorted(configuration):
            lines.append(f"  {key}: {json.dumps(configuration[key])}")
    return "\n".join(lines)


def place_under_version_control(
    dataset_dir: Any,
    configuration: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Make ``dataset_dir`` a DataLad dataset and record its contents.

    Parameters
    ----------
    dataset_dir : path-like
        The stimulus set to place under version control.
    configuration : dict, optional
        The specification the set was built from, recorded in the
        commit message.

    Returns
    -------
    dict
        The directory placed under version control and the commit
        message used.

    Raises
    ------
    ValueError
        If the set sits below a directory shared with other accounts.
    ImportError
        If datalad is not installed.
    """
    _reject_shared_directory(dataset_dir)
    api = _datalad_api()
    path = str(Path(dataset_dir))

    # Written before the dataset is created, so that the first save
    # already sorts files between git and the annex.
    (Path(dataset_dir) / ".gitattributes").write_text(GITATTRIBUTES)

    # DataLad renders a result line per path it touches, so a set of
    # four hundred images wrote four hundred lines to stdout. What
    # happened is in the return value and in the commit.
    api.create(path=path, force=True, result_renderer="disabled")
    message = commit_message(configuration)
    api.save(
        dataset=path,
        path=path,
        message=message,
        result_renderer="disabled",
    )

    return {"dataset_dir": path, "message": message}
