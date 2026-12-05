"""Which revision of a source a stimulus set was built from.

A dataset on the Hugging Face Hub is a git repository, so its name
identifies a repository whose contents change: two downloads of
``ILSVRC/imagenet-1k`` a year apart can read different images. An item
is recorded by its position in the split the source published, and a
position means nothing against a repository that moves, so the
revision belongs in the record beside it.

:func:`resolve_revision` settles the commit a download will read, once
per download. :func:`source_version` renders it for
``dataset_description.json``. A source fetched from its publisher over
plain HTTP has no revision to resolve, and records none.
"""

import warnings
from typing import Any, Dict, Optional

HOST = "https://huggingface.co"


def _api() -> Any:
    """The Hub client.

    Imported inside the function.
    """
    from huggingface_hub import HfApi

    return HfApi()


def _head(repo_id: str, token: Optional[str] = None) -> str:
    """The commit the repository currently points at.

    ``token`` is passed with the request, so a gated repository is
    read with the caller's credential; without one the client's own
    default applies.
    """
    return _api().dataset_info(repo_id, token=token).sha


def resolve_revision(
    repo_id: str,
    revision: Optional[str] = None,
    token: Optional[str] = None,
) -> str:
    """The commit a download should read, resolved once.

    Parameters
    ----------
    repo_id : str
        The dataset repository, such as ``"ILSVRC/imagenet-1k"``.
    revision : str, optional
        The commit to read; defaults to the current head. Naming one is
        how a stimulus set is rebuilt from its own record.
    token : str, optional
        The Hugging Face token the request is made with, such as
        ``DownloadConfig.auth_token``; the client's default applies
        when it is not given.

    Returns
    -------
    str
        The commit to pass to every read of this download. It is
        resolved once per download and reused, so every split is read
        at the same commit.

    Warns
    -----
    UserWarning
        If ``revision`` is behind the repository's current commit.
        Rebuilding an older set is legitimate; being told the source
        has moved is what separates it from building against a stale
        revision by accident.
    """
    head = _head(repo_id, token)
    if revision is None:
        return head
    if revision != head:
        warnings.warn(
            f"{repo_id} has moved since {revision}: it now points at "
            f"{head}. Reading {revision} as asked.",
            stacklevel=2,
        )
    return revision


def source_version(
    repo_id: Optional[str],
    revision: Optional[str],
) -> Dict[str, Dict[str, str]]:
    """The record of where a set's items were read from.

    Parameters
    ----------
    repo_id : str or None
        The dataset repository, or ``None`` for a source fetched from
        its publisher.
    revision : str or None
        The commit that was read.

    Returns
    -------
    dict
        A ``SourceVersion`` block for ``dataset_description.json``, or
        an empty mapping where there is no revision to record. A
        record that cannot be determined is better absent than
        invented.
    """
    if not repo_id or not revision:
        return {}
    return {
        "SourceVersion": {
            "RepoId": repo_id,
            "Revision": revision,
            "RepoType": "dataset",
            "Host": HOST,
        }
    }
