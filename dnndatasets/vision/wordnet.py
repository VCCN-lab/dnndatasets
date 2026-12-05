"""The WordNet hierarchy of the ImageNet-1K categories, built on demand.

Selecting ImageNet-1K categories by WordNet node needs the hypernym
path of each of the 1000 categories. That table is derived here, from
two inputs that are both accounted for: the synsets in
:mod:`imagenet1k_classes`, which record the Hub repository and
revision they were taken from, and WordNet, whose licence and citation
are read from the installed corpus.

Where several of a synset's hypernym paths are equally long, the one
whose node names sort last is taken. WordNet singles none of them out
(a missile reaches the root as a weapon and as a vehicle by paths of the
same length), so this is a convention, and it decides which ancestors a
class is counted under. It is stated in the record written beside each
dataset for that reason.

The convention is imposed here. ``hypernym_paths`` does not return
the paths in a stable order: the same synset yields a different first
maximal path in different processes. Sorting on the names the table
itself carries gives the same table on every run and makes the choice
checkable from the artefact.
"""

import csv
import gzip
import hashlib
import io
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

from dnndatasets.vision.imagenet1k_classes import IMAGENET1K_SYNSETS

#: The release the table is derived from.
WORDNET_VERSION = "3.0"

#: Name the table is written under, in the cache and in a dataset.
TABLE_NAME = "hierarchy.tsv.gz"

#: Where the vendored synsets came from, repeated into each dataset so
#: the table can be rebuilt from the record alone.
SYNSET_SOURCE = (
    "ILSVRC/imagenet-1k on the Hugging Face Hub, revision "
    "49e2ee26f3810fb5a7536bbf732a7b07389a47b5 (Apache-2.0, "
    "Copyright 2022 the HuggingFace Datasets Authors)"
)

_CORPUS = "wordnet"
_SUBDIRECTORY = "wordnet"

#: Names the convention of :func:`_canonical_path`. It is part of the
#: cache fingerprint, so changing the rule invalidates cached
#: tables.
_TIE_BREAK = "names-sort-last"


def _corpus_installed() -> bool:
    """Whether a WordNet corpus is on nltk's local search path.

    A directory ``corpora/wordnet`` or an archive
    ``corpora/wordnet.zip`` under any entry of ``nltk.data.path``
    counts. Nothing is fetched to answer this.
    """
    import nltk

    return any(
        (Path(root) / "corpora" / name).exists()
        for root in nltk.data.path
        for name in (_CORPUS, f"{_CORPUS}.zip")
    )


def _corpus():
    """Return the WordNet reader, fetching the corpus if it is absent.

    The corpus is about 11 MB and is kept by nltk outside this package,
    so it is downloaded once per machine. An installed corpus is found
    on the local search path, without opening a URL.
    """
    import nltk
    from nltk.corpus import wordnet

    if not _corpus_installed():
        nltk.download(_CORPUS, quiet=True)
    return wordnet


def _named_path(path) -> List[Tuple[str, str]]:
    """Return the first lemma name and definition of each node on
    ``path``.
    """
    return [(node.lemmas()[0].name(), node.definition()) for node in path]


def _canonical_path(synset) -> List[Tuple[str, str]]:
    """Return one longest hypernym path, as (name, gloss) pairs.

    Among the longest, the path whose names sort last. See the module
    docstring: WordNet's own ordering is not stable between processes,
    so the tie has to be broken on something that is.
    """
    named = [_named_path(path) for path in synset.hypernym_paths()]
    longest = max(len(path) for path in named)
    return max(
        (path for path in named if len(path) == longest),
        key=lambda path: [name for name, _ in path],
    )


def _canonical_paths() -> List[List[Tuple[str, str]]]:
    """The canonical path of every ImageNet-1K category, in label order."""
    wordnet = _corpus()
    return [
        _canonical_path(
            wordnet.synset_from_pos_and_offset("n", int(synset_id[1:]))
        )
        for synset_id in IMAGENET1K_SYNSETS
    ]


def _header(depth: int) -> List[str]:
    """Return the table's column names for a hierarchy ``depth`` levels
    deep.
    """
    columns = ["class_id", "synset_id", "class_name"]
    for level in range(1, depth + 1):
        columns += [
            f"category_level-{level}",
            f"description_level-{level}",
            f"num_classes_level-{level}",
        ]
    return columns


def build_hierarchy_table(destination: Path) -> Path:
    """Write the hierarchy of the 1000 categories to ``destination``."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    paths = _canonical_paths()
    under: Dict[str, int] = Counter()
    for path in paths:
        for name in {name for name, _ in path}:
            under[name] += 1

    columns = _header(max(len(path) for path in paths))
    rows = io.StringIO()
    writer = csv.writer(rows, delimiter="\t", lineterminator="\n")
    writer.writerow(columns)
    for index, (synset_id, path) in enumerate(zip(IMAGENET1K_SYNSETS, paths)):
        row = [index, synset_id, path[-1][0]]
        for name, gloss in path:
            row += [name, gloss, under[name]]
        writer.writerow(row + [""] * (len(columns) - len(row)))

    # mtime=0, so two datasets built from the same specification carry
    # byte-identical tables. gzip stamps the current time otherwise.
    destination.write_bytes(
        gzip.compress(rows.getvalue().encode("utf-8"), mtime=0)
    )
    return destination


def _fingerprint() -> str:
    """Identify what a cached table was built from and how."""
    inputs = "\n".join(
        (WORDNET_VERSION, _TIE_BREAK, *IMAGENET1K_SYNSETS)
    ).encode("utf-8")
    return hashlib.sha256(inputs).hexdigest()[:12]


def cached_hierarchy_table(cache_dir: Path) -> Path:
    """Return the table under ``cache_dir``, building it if absent.

    Resolving a node happens before anything is downloaded, and a
    second download should not rebuild the table, so it is kept with
    the dataset's other cached material. The name carries a fingerprint
    of the synsets, the WordNet release and the tie-breaking rule, so a
    table cached by a different version of any of them is not reused.
    """
    table = (
        Path(cache_dir) / _SUBDIRECTORY / f"hierarchy-{_fingerprint()}.tsv.gz"
    )
    if table.is_file():
        return table
    return build_hierarchy_table(table)


def classes_under_each_node(table: Path) -> Dict[str, int]:
    """How many of the 1000 categories each node holds, per ``table``."""
    under: Dict[str, int] = Counter()
    with gzip.open(Path(table), "rt") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            nodes = {
                row[column]
                for column in row
                if column.startswith("category_level-") and row[column]
            }
            for node in nodes:
                under[node] += 1
    return under


def selected_by_node(subset_config) -> bool:
    """Whether a specification was resolved through the hierarchy.

    Asked of the configuration. ``create_wordnet_config`` resolves
    the node on a throwaway instance
    and hands back a configuration carrying the resolved ``category_ids``.
    The instance that performs the download therefore runs no hierarchy
    query, while ``SubsetInfo`` still records ``ParentCategory``. The
    record therefore decides whether the table travels with the data.
    """
    return bool(getattr(subset_config, "parent_category", None))


def _provenance() -> str:
    """Return the text describing how the table was derived."""
    wordnet = _corpus()
    return (
        "WordNet hierarchy of the ImageNet-1K categories\n"
        "==============================================\n\n"
        f"{TABLE_NAME} records, for each of the 1000 categories, one\n"
        "hypernym path from the WordNet root and how many of the 1000\n"
        "categories each node on that path holds. The categories of this\n"
        "dataset were selected with it.\n\n"
        "It is derived, not published. Two inputs:\n\n"
        f"  WordNet {WORDNET_VERSION}, Princeton University. See LICENSE\n"
        "  beside this file, whose terms require that notice on every\n"
        "  copy, including modified ones such as this table.\n\n"
        f"  The synset of each category, taken from {SYNSET_SOURCE}.\n\n"
        "Where several of a synset's hypernym paths are equally long,\n"
        "the one whose node names sort last is taken. WordNet singles\n"
        "none of them out, so this is a convention. It decides which\n"
        "ancestors a category is counted under: a missile reaches the\n"
        "root as a weapon and as a vehicle by paths of equal length.\n"
        "The convention is imposed here because WordNet does not\n"
        "return the paths in a stable order between processes.\n\n"
        "Cite WordNet as:\n\n"
        f"{wordnet.citation()}\n"
    )


def write_wordnet_sourcedata(dataset_dir: Path, table: Path) -> Path:
    """Copy the table into a dataset, with its licence and provenance.

    Returns the path of the copied table.
    """
    directory = Path(dataset_dir) / "sourcedata" / _SUBDIRECTORY
    directory.mkdir(parents=True, exist_ok=True)

    copied = directory / TABLE_NAME
    shutil.copyfile(Path(table), copied)
    (directory / "LICENSE").write_text(_corpus().license())
    (directory / "README.txt").write_text(_provenance())
    return copied
