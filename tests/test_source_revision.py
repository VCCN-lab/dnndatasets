"""Which revision of a source a stimulus set was built from.

A Hub dataset is a git repository, so "ILSVRC/imagenet-1k" names a
place, not a version. A download resolves the revision once, passes it
to the Hub so the download is pinned to what it records, and writes it
into ``dataset_description.json``.

The revision matters because an item is recorded by its position:
``identifier`` is where the item sits in the split the source
published. A position is meaningful only against a fixed revision, and
item-level exclusion is built on positions.

Resolving once matters because ImageNet-1K calls ``load_dataset`` four
times, and one resolution keeps all four on the same commit.

``_HEAD`` is the revision the vendored ImageNet-1K synsets name as
their source.
"""

import pytest

from dnndatasets.sources import resolve_revision, source_version

_REPO = "ILSVRC/imagenet-1k"
_HEAD = "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"


@pytest.fixture
def hub(hub_api):
    """Stand in for the Hub, recording what it was asked."""
    return hub_api(_HEAD)


def test_the_current_revision_is_resolved_where_none_is_given(hub):
    """Without a named revision, the current head is resolved, and one
    resolution makes one request to the Hub."""
    assert resolve_revision(_REPO) == _HEAD
    assert len(hub) == 1


def test_naming_the_current_revision_is_not_reported(hub):
    """Naming the current head raises no warning."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resolve_revision(_REPO, _HEAD) == _HEAD


def test_a_source_outside_the_hub_records_nothing():
    """Seven of the twelve datasets fetch plain HTTP from their
    publisher, where there is no revision to resolve, and a repository
    may have no resolved revision. A record that cannot be determined
    is better absent than invented."""
    assert source_version(None, None) == {}
    assert source_version(_REPO, None) == {}
