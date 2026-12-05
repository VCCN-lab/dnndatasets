"""A singular split selects what a one-element list of splits selects.

AudioSet, VGGSound, FSD50K and ecoset declare ``splits`` with a
default of their own. Each accepts a singular ``split`` naming one of
the splits it publishes, and reads it as the one-element ``splits``:
the two configurations agree on every field the dataset selects by,
which are the fields its directory name is written from. A ``split``
given together with a ``splits`` list other than the default is
refused.

Nothing reaches the network: only configurations are built.
"""

import dataclasses

import pytest

from dnndatasets.audition.audioset import AudioSetSubsetConfig
from dnndatasets.audition.fsd50k import Fsd50kSubsetConfig
from dnndatasets.audition.vggsound import VggsoundSubsetConfig
from dnndatasets.vision.ecoset import EcosetSubsetConfig

#: Per dataset, its configuration class.
_DATASETS = {
    "audioset": AudioSetSubsetConfig,
    "ecoset": EcosetSubsetConfig,
    "fsd50k": Fsd50kSubsetConfig,
    "vggsound": VggsoundSubsetConfig,
}

#: One published split per dataset, as ``(name, split)``. Each
#: dataset's ``__post_init__`` reads a singular split the same way
#: whichever published split it names.
_PUBLISHED = [
    ("audioset", "balanced_train"),
    ("ecoset", "val"),
    ("fsd50k", "eval"),
    ("vggsound", "test"),
]

#: Per dataset, a singular split and a list of published splits that
#: is neither that split alone nor the class's default.
_CONFLICTS = {
    "audioset": ("eval", ["balanced_train"]),
    "ecoset": ("val", ["train", "test"]),
    "fsd50k": ("eval", ["dev"]),
    "vggsound": ("test", ["train"]),
}


def _selection(config):
    """Every field of ``config`` except the singular ``split``.

    ``split`` records how the caller spelled the request; the
    remaining fields are what the dataset selects by.
    """
    fields = dataclasses.asdict(config)
    fields.pop("split")
    return fields


@pytest.mark.parametrize("name, split", _PUBLISHED)
def test_a_singular_split_builds_the_configuration_its_list_builds(
    name, split
):
    """``split=s`` builds a configuration holding ``splits == [s]``
    that agrees on every selecting field with ``splits=[s]``."""
    config_class = _DATASETS[name]

    singular = config_class(split=split)
    listed = config_class(splits=[split])

    assert list(singular.splits) == [split]
    assert _selection(singular) == _selection(listed)


@pytest.mark.parametrize("name", sorted(_CONFLICTS))
def test_a_split_given_with_other_splits_is_refused(name):
    """A ``split`` given together with a ``splits`` list other than
    the class's default raises a ``ValueError`` naming the split."""
    config_class = _DATASETS[name]
    split, splits = _CONFLICTS[name]

    with pytest.raises(ValueError, match="split"):
        config_class(split=split, splits=splits)
