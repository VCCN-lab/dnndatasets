"""Tests that dataset metadata uses controlled vocabularies.

The dataset overview page lets a reader narrow the datasets by what
they are for and what may be done with them. Filtering works only if
those fields are drawn from a fixed set, so ``tasks``, ``license_id``
and ``modality`` each come from a vocabulary in
``dnndatasets.vocabulary``.

Licences are prose (for example "ImageNet Terms of Access
(Non-commercial research only)" or "See Foodspotting terms of use"),
so there is nothing in them to filter on. Each dataset therefore
carries three things: the prose licence, an identifier to filter on,
and, where the identifier does not explain itself, a link to the
terms.

``DatasetInfo.source_ref_form`` names, from a fixed set of forms, how
an events row's ``source_ref`` says where its item sits in the source:
a split position for a Hub-streamed split, an archive path, the
publisher's filename, an identity path, or a segment reference for an
index that names YouTube videos and no files.
"""

import re

import pytest

from dnndatasets.registry import get_dataset_info, list_available_datasets

_URL = re.compile(r"^https?://\S+$")


@pytest.fixture(scope="module")
def dataset_infos():
    """The metadata of every built-in dataset, by name."""
    from dnndatasets.builtin import BUILTIN_DATASETS

    return [(name, cls().info) for name, cls in BUILTIN_DATASETS]


def test_every_task_comes_from_the_vocabulary(dataset_infos):
    """Every dataset declares at least one task tag, every tag is in the
    task vocabulary, and every vocabulary entry is used, since a tag no
    dataset carries renders as a filter matching nothing."""
    from dnndatasets.vocabulary import TASKS

    offenders = {
        name: sorted(set(info.tasks) - set(TASKS))
        for name, info in dataset_infos
        if set(info.tasks) - set(TASKS)
    }
    untagged = [name for name, info in dataset_infos if not info.tasks]
    used = {tag for _, info in dataset_infos for tag in info.tasks}
    unused = sorted(set(TASKS) - used)

    assert not offenders, (
        f"task tags outside the published vocabulary {sorted(TASKS)}: "
        f"{offenders}"
    )
    assert not untagged, f"datasets with no task tag: {untagged}"
    assert not unused, f"task tags no dataset uses: {unused}"


def test_every_dataset_has_a_licence_identifier(dataset_infos):
    """Every dataset's licence identifier is in the licence vocabulary,
    and the prose licence is kept: the identifier filters, the prose
    tells a human what it means. Every licence URL a dataset sets is an
    http or https URL.

    "custom" and "mixed" say nothing on their own: a reader told a
    dataset is "Research Use Only" learns nothing actionable unless the
    terms are one click away, so those identifiers link to their terms.
    A CC identifier needs no link, since it names a published deed.
    """
    from dnndatasets.vocabulary import LICENSE_IDS, LICENSE_IDS_REQUIRING_URL

    for name, info in dataset_infos:
        assert info.license_id in LICENSE_IDS, (name, info.license_id)
        assert (info.license or "").strip(), f"{name}: no prose licence"
        if info.license_url:
            assert _URL.match(info.license_url), (name, info.license_url)
        if info.license_id in LICENSE_IDS_REQUIRING_URL:
            assert info.license_url, f"{name}: no URL points at the terms"


def test_modality_is_one_of_the_known_kinds(dataset_infos):
    """Every dataset's modality is in the modality vocabulary."""
    from dnndatasets.vocabulary import MODALITIES

    offenders = {
        name: info.modality
        for name, info in dataset_infos
        if info.modality not in MODALITIES
    }

    assert (
        not offenders
    ), f"modalities outside {sorted(MODALITIES)}: {offenders}"


# AudioSet and VGGSound publish an index and no audio: a row is a
# YouTube video and a time window, with no file to name. That is why
# there are five forms and not four.
FORMS = (
    "split-position",
    "archive-path",
    "published-filename",
    "identity-path",
    "segment-reference",
)


def test_every_registered_dataset_declares_a_defined_form():
    """Every registered dataset declares one of the defined forms, and
    the datasets do not all share one inherited form."""
    forms = {
        name: get_dataset_info(name).source_ref_form
        for name in list_available_datasets()
    }

    assert len(forms) == 13, sorted(forms)
    assert set(forms.values()) <= set(FORMS), forms
    assert len(set(forms.values())) >= 3, forms
