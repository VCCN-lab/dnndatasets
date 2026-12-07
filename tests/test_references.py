"""Tests for the BibTeX entry written beside every dataset.

Each entry is rendered from a structured reference per dataset,
transcribed from the citation and authors that dataset declares. It
carries an entry type matching the venue, a year, and author and title
fields that a bibliography style can render. Where a dataset declares
its full author list, the entry names every author.

A dataset with no structured reference still produces a usable entry:
a ``@misc`` carrying the declared citation verbatim.
"""

import re

import pytest

from dnndatasets.citations import references

# Every dataset that declares a citation. The list is explicit, so
# adding a dataset without a reference fails here.
_DATASETS = (
    "audioset",
    "digiface1m5",
    "digiface1m72",
    "ecoset",
    "esc50",
    "food101",
    "fsd50k",
    "hmdb51",
    "imagenet1k",
    "natural_sounds_165",
    "ucf101",
    "vggsound",
)

_ENTRY = re.compile(r"^@(?P<type>[a-z]+)\{(?P<key>[^,]+),$")


def _fields(entry):
    """The field names and values of a rendered entry."""
    found = {}
    for line in entry.splitlines()[1:]:
        if "=" not in line:
            continue
        name, _, value = line.partition("=")
        found[name.strip()] = value.strip().rstrip(",").strip("{}")
    return found


@pytest.mark.parametrize("name", _DATASETS)
def test_every_entry_is_renderable(name):
    """Every dataset declaring a citation has a structured reference,
    rendered as a BibTeX entry of a known type whose author field does
    not end mid-initial, as in ``Piczak, K``."""
    assert name in references.REFERENCES, (
        f"{name} declares a citation but has no structured reference, so "
        f"its BibTeX entry would fall back to the free text"
    )
    entry = references.bibtex(references.REFERENCES[name])
    head = _ENTRY.match(entry.splitlines()[0])

    assert head, f"{name}: first line is not a BibTeX entry header"
    assert head.group("type") in {
        "article",
        "inproceedings",
        "techreport",
        "misc",
        "book",
    }, f"{name}: {head.group('type')} is not an entry type used here"
    assert entry.rstrip().endswith("}")

    fields = _fields(entry)
    assert "year" in fields, f"{name}: no year, so no style can render it"
    assert fields["year"].isdigit()
    assert len(fields.get("title", "")) > 12, f"{name}: degenerate title"
    assert len(fields.get("author", "")) > 6, f"{name}: truncated author"
    assert not re.search(
        r",\s*[A-Z]$", fields["author"]
    ), f"{name}: author {fields['author']!r} ends at an initial"


def test_a_conference_paper_is_not_recorded_as_an_article():
    """Food-101, published at ECCV, is rendered @inproceedings."""
    entry = references.bibtex(references.REFERENCES["food101"])

    assert entry.startswith("@inproceedings{")
    assert "booktitle" in _fields(entry)


def test_the_fields_match_what_the_dataset_declared():
    """ESC-50's entry carries the year, pages and DOI it declares."""
    fields = _fields(references.bibtex(references.REFERENCES["esc50"]))

    assert fields["year"] == "2015"
    assert fields["pages"] == "1015--1018"
    assert fields["doi"] == "10.1145/2733373.2806390"
    assert fields["author"].startswith("Piczak")


def test_the_imagenet_entry_names_every_declared_author():
    """ImageNet-1K declares its twelve authors, and its article in the
    publisher's record has volume, issue, pages and DOI; the entry
    carries all of them, in the declared order."""
    fields = _fields(references.bibtex(references.REFERENCES["imagenet1k"]))
    authors = fields["author"].split(" and ")

    assert len(authors) == 12
    assert authors[0] == "Russakovsky, O."
    assert authors[-1] == "Fei-Fei, L."
    assert "others" not in authors
    assert fields["volume"] == "115"
    assert fields["number"] == "3"
    assert fields["pages"] == "211--252"
    assert fields["doi"] == "10.1007/s11263-015-0816-y"


def test_a_dataset_without_a_reference_falls_back_to_the_free_text():
    """A dataset without a structured reference gets a @misc entry
    carrying its free-text citation."""
    entry = references.bibtex_from_citation(
        "zzz", "Someone, A. B. (1999). A title. A venue."
    )

    assert entry.startswith("@misc{zzz,")
    fields = _fields(entry)
    assert fields["year"] == "1999"
    assert "Someone, A. B. (1999). A title. A venue." in entry
