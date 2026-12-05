"""Two-step access for datasets released under an agreement.

Some datasets are handed over only after the user accepts a data use
agreement or a licence and receives a credential in return. The package
downloads those in two steps:

1. The user accepts the terms at the publisher's own page and obtains
   the credential.
2. The user passes it in :class:`~dnndatasets.base.DownloadConfig`, and
   the downloader uses it to fetch and unpack.

A dataset declares the gate through :class:`AccessRequirement` on its
:class:`~dnndatasets.base.DatasetInfo`. The requirement records *which*
configuration field carries the credential and *where* the terms are
accepted. It never holds the credential: the user supplies it after
accepting the terms.
"""

from dataclasses import dataclass
from typing import Any

# Fields of DownloadConfig that may carry a credential. An
# AccessRequirement names one of these fields and stores no value.
CREDENTIAL_FIELDS = ("password", "auth_token", "username")


class DatasetAccessError(RuntimeError):
    """A gated dataset was requested without the credential it needs."""


@dataclass(frozen=True)
class AccessRequirement:
    """Declares that a dataset is released under an agreement.

    Parameters
    ----------
    credential
        Name of the :class:`~dnndatasets.base.DownloadConfig` field the
        user puts the credential in, one of :data:`CREDENTIAL_FIELDS`.
    obtain_url
        Page where the terms are accepted and the credential issued.
    instructions
        What the user has to do there, shown when the credential is
        missing.
    """

    credential: str
    obtain_url: str
    instructions: str = ""

    def __post_init__(self) -> None:
        """Check that ``credential`` names a DownloadConfig field and that
        ``obtain_url`` is not blank.
        """
        if self.credential not in CREDENTIAL_FIELDS:
            raise ValueError(
                f"credential must name a DownloadConfig field, one of "
                f"{list(CREDENTIAL_FIELDS)}; got {self.credential!r}."
            )
        if not self.obtain_url.strip():
            raise ValueError(
                "obtain_url must give the page where the terms are "
                "accepted; a gate with nowhere to go leaves the user "
                "unable to proceed."
            )


def requires_agreement(info: Any) -> bool:
    """Return whether a dataset is released under an agreement."""
    return getattr(info, "access", None) is not None


def resolve_credential(info: Any, config: Any) -> str:
    """Return the credential for a gated dataset.

    Parameters
    ----------
    info
        Dataset metadata carrying an :class:`AccessRequirement`.
    config
        Download configuration the user supplied it in.

    Returns
    -------
    str
        The credential, stripped of surrounding whitespace.

    Raises
    ------
    DatasetAccessError
        When no credential was supplied, or when it is blank. The
        message names the dataset and where to accept its terms, and
        never echoes what was supplied.
    ValueError
        When the dataset declares no agreement, so there is nothing to
        resolve.
    """
    requirement = getattr(info, "access", None)
    if requirement is None:
        raise ValueError(
            f"{info.name} is not released under an agreement, so it has "
            f"no credential to resolve."
        )

    supplied = getattr(config, requirement.credential, None)
    if supplied is None or not str(supplied).strip():
        raise DatasetAccessError(
            f"{info.name} is released under an agreement and cannot be "
            f"downloaded without the credential it grants. Accept the "
            f"terms at {requirement.obtain_url}, then pass what you "
            f"receive as DownloadConfig({requirement.credential}=...). "
            f"{requirement.instructions}".strip()
        )
    return str(supplied).strip()
