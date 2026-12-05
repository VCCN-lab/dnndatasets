"""A generic subset configuration names a set as the dataset's own does.

A caller reaching a dataset through the registry may hold the generic
:class:`~dnndatasets.base.SubsetConfig` and set the dataset's own
fields on it as attributes. The directory the set is written to is
named from the dataset's own configuration class, so each of those
fields reaches the name exactly as it does when the caller builds the
dataset's class directly. A field the dataset's class does not declare
is refused with a ``TypeError`` naming it.

Every dataset rebuilds through ``base.coerce_subset_config``, so the
cases are one dataset declaring no renamed fields (ecoset) and one
declaring ``subset_config_renames`` (HMDB51, through ``zip_video``).
"""

import dataclasses

import pytest

from dnndatasets.base import DownloadConfig, SubsetConfig
from dnndatasets.builtin import register_builtin_datasets
from dnndatasets.registry import create_dataset_downloader, subset_config_class

#: Per dataset, a selection holding at least one field the generic
#: configuration does not declare, each of which the dataset's own
#: directory name carries.
_SELECTIONS = {
    "ecoset": {
        "splits": ["train"],
        "num_categories": 5,
        "files_per_category": 4,
    },
    "hmdb51": {"num_classes": 2, "clips_per_class": 1},
}

_NAMES = sorted(_SELECTIONS)

#: Per dataset whose own configuration takes a singular ``split``, a
#: split name it accepts.
_SPLITS = {
    "food101": "test",
}


@pytest.fixture(autouse=True)
def registered():
    """Register every shipped dataset before a test reaches one."""
    register_builtin_datasets()


def _generic(fields):
    """A generic configuration holding ``fields``.

    Fields the generic class declares are passed to it; the rest are
    set on the instance as attributes.
    """
    declared = {field.name for field in dataclasses.fields(SubsetConfig)}
    config = SubsetConfig(
        **{key: value for key, value in fields.items() if key in declared}
    )
    for key, value in fields.items():
        if key not in declared:
            setattr(config, key, value)
    return config


def _directory(name, subset_config, data_dir):
    """The directory ``name`` writes ``subset_config``'s set to."""
    downloader = create_dataset_downloader(
        name,
        config=DownloadConfig(
            data_dir=str(data_dir),
            subset_config=subset_config,
            verbose=False,
        ),
    )
    return downloader.get_dataset_dir()


@pytest.mark.parametrize("name", _NAMES)
def test_a_generic_configuration_names_the_set_as_its_own(name, tmp_path):
    """A generic configuration carrying the dataset's fields as
    attributes is written to the directory the dataset's own
    configuration with the same fields is written to."""
    fields = _SELECTIONS[name]
    own = subset_config_class(name)(**fields)

    expected = _directory(name, own, tmp_path)
    reached = _directory(name, _generic(fields), tmp_path)

    assert expected != tmp_path / f"ds-{name}"
    assert reached == expected


@pytest.mark.parametrize("name", _NAMES)
def test_a_field_the_dataset_does_not_declare_is_refused(name, tmp_path):
    """A generic configuration carrying a field the dataset's own
    class does not declare raises a ``TypeError`` naming the field."""
    generic = _generic({**_SELECTIONS[name], "undeclared_choice": 3})

    with pytest.raises(TypeError, match="undeclared_choice"):
        _directory(name, generic, tmp_path)


@pytest.mark.parametrize("name", sorted(_SPLITS))
def test_a_generic_singular_split_names_the_set_as_its_own(name, tmp_path):
    """A generic configuration given a singular ``split`` is written
    to the directory the dataset's own configuration given the same
    ``split`` is written to."""
    split = _SPLITS[name]
    own = subset_config_class(name)(split=split)

    expected = _directory(name, own, tmp_path)
    reached = _directory(name, SubsetConfig(split=split), tmp_path)

    assert reached == expected
