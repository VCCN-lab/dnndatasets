"""Bibliographic references for the source datasets.

Each entry is transcribed from the citation and the authors the dataset
declares in its :class:`DatasetInfo`. ImageNet-1K's entry also carries
the volume, issue, pages and DOI of its article as the publisher
records them.

Titles keep the capitalization of the declared citation, and page ranges
are written with the en dash BibTeX expects. Any other field absent
from a declared citation is absent here: UCF101's report names no
institution, and none is given.
"""

import re
from dataclasses import dataclass
from typing import Dict, Optional

#: Order fields are written in, so two renderings of one reference agree.
_FIELD_ORDER = (
    "author",
    "title",
    "booktitle",
    "journal",
    "volume",
    "number",
    "pages",
    "year",
    "doi",
    "url",
    "note",
)


@dataclass(frozen=True)
class Reference:
    """One bibliographic reference, as BibTeX fields."""

    entry_type: str
    author: str
    title: str
    year: int
    booktitle: Optional[str] = None
    journal: Optional[str] = None
    volume: Optional[str] = None
    number: Optional[str] = None
    pages: Optional[str] = None
    doi: Optional[str] = None
    url: Optional[str] = None
    note: Optional[str] = None


def _key(name: str) -> str:
    """Return ``name`` with hyphens and spaces replaced by underscores."""
    return name.replace("-", "_").replace(" ", "_")


def _derived_key(reference: Reference) -> str:
    """A cite key from the first author's surname and the year."""
    surname = reference.author.split(",")[0].split(" and ")[0]
    return f"{_key(surname.lower().replace(' ', ''))}{reference.year}"


def bibtex(reference: Reference, key: Optional[str] = None) -> str:
    r"""Render ``reference`` as a BibTeX entry.

    ``key`` defaults to the first author and the year. The dataset name
    is passed instead where the prose cites it, so that the ``\citep``
    in the LaTeX boilerplate resolves against this entry.
    """
    lines = [f"@{reference.entry_type}{{{key or _derived_key(reference)},"]
    for field in _FIELD_ORDER:
        value = getattr(reference, field, None)
        if value:
            lines.append(f"  {field} = {{{value}}},")
    lines.append("}")
    return "\n".join(lines)


def bibtex_for(name: str) -> Optional[str]:
    """The entry for a registered dataset, or ``None`` if there is none."""
    reference = REFERENCES.get(name)
    if reference is None:
        return None
    return bibtex(reference, key=name)


def bibtex_from_citation(name: str, citation: str) -> str:
    """Render a dataset with no structured reference.

    The declared citation is kept verbatim in ``note``. Where the
    facts are not separated in the metadata, the entry says so.

    Raises
    ------
    ValueError
        If ``citation`` is empty.
    """
    if not citation.strip():
        raise ValueError(f"{name} has no citation to render as a BibTeX entry")
    year = re.search(r"\b(?:19|20)\d{2}\b", citation)
    lines = [f"@misc{{{_key(name)},", f"  title = {{{name}}},"]
    if year:
        lines.append(f"  year = {{{year.group()}}},")
    lines.append(f"  note = {{{citation.strip()}}},")
    lines.append("}")
    return "\n".join(lines)


REFERENCES: Dict[str, Reference] = {
    "audioset": Reference(
        entry_type="inproceedings",
        author=(
            "Gemmeke, J. F. and Ellis, D. P. W. and Freedman, D. and "
            "Jansen, A. and Lawrence, W. and Moore, R. C. and "
            "Plakal, M. and Ritter, M."
        ),
        title=(
            "Audio Set: An ontology and human-labeled dataset for "
            "audio events"
        ),
        booktitle="ICASSP 2017",
        pages="776--780",
        year=2017,
        doi="10.1109/ICASSP.2017.7952261",
    ),
    "digiface1m5": Reference(
        entry_type="inproceedings",
        author=(
            "Bae, Gwangbin and de La Gorce, Martin and "
            "Baltru{\\v{s}}aitis, Tadas and Hewitt, Charlie and "
            "Chen, Dong and Valentin, Julien and Cipolla, Roberto and "
            "Shen, Jingjing"
        ),
        title=(
            "DigiFace-1M: 1 Million Digital Face Images for Face "
            "Recognition"
        ),
        booktitle="WACV 2023",
        year=2023,
    ),
    "ecoset": Reference(
        entry_type="article",
        author=(
            "Mehrer, J. and Spoerer, C. J. and Jones, E. C. and "
            "Kriegeskorte, N. and Kietzmann, T. C."
        ),
        title=(
            "An ecologically motivated image dataset for deep learning "
            "yields better models of human vision"
        ),
        journal="PNAS",
        volume="118",
        number="8",
        pages="e2011417118",
        year=2021,
    ),
    "esc50": Reference(
        entry_type="inproceedings",
        author="Piczak, K. J.",
        title="ESC: Dataset for environmental sound classification",
        booktitle="ACM MM'15",
        pages="1015--1018",
        year=2015,
        doi="10.1145/2733373.2806390",
    ),
    "food101": Reference(
        entry_type="inproceedings",
        author=("Bossard, Lukas and Guillaumin, Matthieu and Van Gool, Luc"),
        title=(
            "Food-101 -- Mining Discriminative Components with Random "
            "Forests"
        ),
        booktitle="European Conference on Computer Vision",
        year=2014,
    ),
    "fsd50k": Reference(
        entry_type="article",
        author=(
            "Fonseca, E. and Favory, X. and Pons, J. and Font, F. and "
            "Serra, X."
        ),
        title="FSD50K: An Open Dataset of Human-Labeled Sound Events",
        journal="IEEE/ACM TASLP",
        volume="30",
        pages="829--852",
        year=2022,
    ),
    "hmdb51": Reference(
        entry_type="inproceedings",
        author=(
            "Kuehne, H. and Jhuang, H. and Garrote, E. and Poggio, T. "
            "and Serre, T."
        ),
        title="HMDB: A large video database for human motion recognition",
        booktitle="ICCV",
        year=2011,
    ),
    "imagenet1k": Reference(
        entry_type="article",
        author=(
            "Russakovsky, O. and Deng, J. and Su, H. and Krause, J. and "
            "Satheesh, S. and Ma, S. and Huang, Z. and Karpathy, A. and "
            "Khosla, A. and Bernstein, M. and Berg, A. C. and Fei-Fei, L."
        ),
        title="ImageNet Large Scale Visual Recognition Challenge",
        journal="IJCV",
        volume="115",
        number="3",
        pages="211--252",
        year=2015,
        doi="10.1007/s11263-015-0816-y",
    ),
    "natural_sounds_165": Reference(
        entry_type="article",
        author=(
            "Norman-Haignere, S. and Kanwisher, N. G. and " "McDermott, J. H."
        ),
        title=(
            "Distinct cortical pathways for music and speech revealed by "
            "hypothesis-free voxel decomposition"
        ),
        journal="Neuron",
        volume="88",
        number="6",
        pages="1281--1296",
        year=2015,
        doi="10.1016/j.neuron.2015.11.035",
    ),
    "ucf101": Reference(
        entry_type="techreport",
        author="Soomro, K. and Zamir, A. R. and Shah, M.",
        title=(
            "UCF101: A dataset of 101 human action classes from videos "
            "in the wild"
        ),
        number="CRCV-TR-12-01",
        year=2012,
    ),
    "vggsound": Reference(
        entry_type="inproceedings",
        author=("Chen, H. and Xie, W. and Vedaldi, A. and Zisserman, A."),
        title="VGG-Sound: A large-scale audio-visual dataset",
        booktitle="ICASSP 2020",
        pages="721--725",
        year=2020,
        doi="10.1109/ICASSP40776.2020.9053174",
    ),
}

#: The two DigiFace releases are described by one paper.
REFERENCES["digiface1m72"] = REFERENCES["digiface1m5"]
