"""Tests for datasets gated behind an agreement or a password.

Some datasets are released only after the user accepts a data use
agreement or a licence and receives a credential in return: ecoset's
archive is password protected, NSD requires a signed DUA, CRCNS needs
an approved account. The package downloads those in two steps. The user
accepts the terms at the publisher's own page and obtains the
credential; only then does a downloader use it.

Two properties follow, and both are pinned here.

The gate is preserved. A gated dataset without its credential refuses
to download and says where the terms are accepted. The package ships no
default, no embedded password and no way to proceed without one.

The credential is protected. It is passed in memory and used to fetch
and unpack, and it reaches nothing else: not a repr, not a traceback,
not an error message, and not any file written into the dataset.
"""

import dataclasses

import pytest

_SECRET = "correct-horse-battery-staple"
_TOKEN = "tok-abcdef123456"


@pytest.fixture
def gated_info():
    """A DatasetInfo declaring a password gate."""
    from dnndatasets.access import AccessRequirement
    from dnndatasets.base import DatasetInfo

    return DatasetInfo(
        name="gated-example",
        description="A dataset released only after accepting its licence.",
        access=AccessRequirement(
            credential="password",
            obtain_url="https://example.invalid/licence",
            instructions="Read the licence and note the password.",
        ),
    )


def test_download_config_repr_hides_the_credentials():
    """A repr reaches logs, tracebacks and debuggers.

    The three authentication fields carry either a secret or the
    identity of the person who accepted the terms, so none of them
    belongs in a string that gets pasted into a bug report. Hiding them
    from the repr must not stop them being read.
    """
    from dnndatasets.base import DownloadConfig

    config = DownloadConfig(
        password=_SECRET, auth_token=_TOKEN, username="a.researcher"
    )
    rendered = repr(config) + str(config)

    assert _SECRET not in rendered
    assert _TOKEN not in rendered
    assert "a.researcher" not in rendered
    assert config.password == _SECRET
    assert config.auth_token == _TOKEN


def test_missing_credential_refuses_and_points_at_the_terms(gated_info):
    """A missing credential raises, naming the dataset and the terms page."""
    from dnndatasets.access import DatasetAccessError, resolve_credential
    from dnndatasets.base import DownloadConfig

    with pytest.raises(DatasetAccessError) as excinfo:
        resolve_credential(gated_info, DownloadConfig())

    message = str(excinfo.value)
    assert "https://example.invalid/licence" in message
    assert "gated-example" in message


def test_supplied_credential_is_returned(gated_info):
    """A supplied password is returned as the credential."""
    from dnndatasets.access import resolve_credential
    from dnndatasets.base import DownloadConfig

    config = DownloadConfig(password=_SECRET)

    assert resolve_credential(gated_info, config) == _SECRET


def test_a_blank_credential_is_not_accepted(gated_info):
    """Whitespace must not read as an accepted agreement.

    A config built from an unset environment variable or an empty CLI
    flag arrives as a blank string, which is the absence of a
    credential. A string of spaces is refused.
    """
    from dnndatasets.access import DatasetAccessError, resolve_credential
    from dnndatasets.base import DownloadConfig

    with pytest.raises(DatasetAccessError):
        resolve_credential(gated_info, DownloadConfig(password="   "))


def test_no_shipped_dataset_embeds_a_credential():
    """The package must not carry a way past any agreement.

    An access requirement names the page where the terms are accepted
    and the configuration field that holds the credential, and carries
    no credential of its own.
    """
    from dnndatasets.access import CREDENTIAL_FIELDS, AccessRequirement
    from dnndatasets.builtin import BUILTIN_DATASETS

    for name, downloader_class in BUILTIN_DATASETS:
        access = getattr(downloader_class().info, "access", None)
        if access is None:
            continue
        assert isinstance(access, AccessRequirement)
        assert access.obtain_url, f"{name}: no page to accept terms at"
        # `credential` names the DownloadConfig field to read at
        # download time. It is never the value itself, so no usable
        # secret ships with the package.
        assert access.credential in CREDENTIAL_FIELDS, (
            f"{name}: credential should name a DownloadConfig field, "
            f"one of {sorted(CREDENTIAL_FIELDS)}"
        )
        assert set(dataclasses.asdict(access)) == {
            "credential",
            "obtain_url",
            "instructions",
        }, f"{name}: access requirement grew a field that could hold a secret"


def test_a_gated_dataset_is_reported_as_gated(gated_info):
    """Callers need to ask whether a dataset needs an agreement."""
    from dnndatasets.access import requires_agreement
    from dnndatasets.base import DatasetInfo

    assert requires_agreement(gated_info) is True
    assert requires_agreement(DatasetInfo(name="x", description="y")) is False
