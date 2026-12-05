"""Tests that the WordNet hierarchy is derived at download time.

The hierarchy of the 1000 ImageNet-1K categories is built when a
download needs it, from two inputs that are both accounted for: the
synsets vendored in ``imagenet1k_classes``, which record the Hub
repository and revision they came from, and WordNet itself. A copy is
written into each constructed dataset under ``sourcedata/``, with the
licence and the provenance beside it, so a set built from a hierarchy
query carries the table it was selected by.

The counts asserted here are the ones the documentation quotes, so a
table that changes shape fails here.
"""

import gzip

import pytest

from dnndatasets.vision import wordnet
from dnndatasets.vision.imagenet1k_classes import IMAGENET1K_SYNSETS


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    """The hierarchy built once, as a download would build it."""
    return wordnet.cached_hierarchy_table(
        tmp_path_factory.mktemp("wordnet-cache")
    )


def test_the_table_covers_every_vendored_synset(table):
    """The table holds one row per vendored synset, in order, and the
    node counts match the ones the documentation quotes."""
    rows = gzip.open(table, "rt").read().splitlines()
    header, body = rows[0], rows[1:]
    counts = wordnet.classes_under_each_node(table)

    assert len(body) == len(IMAGENET1K_SYNSETS) == 1000
    assert [line.split("\t")[1] for line in body] == list(IMAGENET1K_SYNSETS)
    assert header.split("\t")[:3] == ["class_id", "synset_id", "class_name"]
    assert counts["entity"] == 1000
    assert counts["animal"] == 398
    assert counts["vehicle"] == 66


def test_building_twice_reuses_the_cached_table(tmp_path):
    """A second request reuses the cached table without rebuilding it."""
    first = wordnet.cached_hierarchy_table(tmp_path)
    stamp = first.stat().st_mtime_ns

    second = wordnet.cached_hierarchy_table(tmp_path)

    assert second == first
    assert second.stat().st_mtime_ns == stamp, "the table was rebuilt"


def test_a_table_built_under_another_convention_is_not_reused(tmp_path):
    """A cached table has to be invalidated when the generator changes.

    A table left under the fixed name ``hierarchy.tsv.gz`` by another
    tie-breaking rule is not handed back, and ``vehicle`` reads 66.
    """
    stale = tmp_path / "wordnet" / "hierarchy.tsv.gz"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"a table from an older rule")

    table = wordnet.cached_hierarchy_table(tmp_path)

    assert table != stale, "the fixed name was reused"
    assert wordnet.classes_under_each_node(table)["vehicle"] == 66


def test_the_table_is_byte_identical_wherever_it_is_built(tmp_path):
    """Two sets built from one specification must carry the same table.

    WordNet does not return a synset's hypernym paths in a stable order
    between processes, so the tie between equally long paths is broken
    on the node names; and the gzip header carries no timestamp.
    """
    first = wordnet.build_hierarchy_table(tmp_path / "one" / "h.tsv.gz")
    second = wordnet.build_hierarchy_table(tmp_path / "two" / "h.tsv.gz")

    assert first.read_bytes() == second.read_bytes()


def test_a_config_from_the_helper_counts_as_selected_by_a_node():
    """The helper resolves the node itself, on another instance.

    ``get_imagenet1k_wordnet_config`` calls the selector on a throwaway
    downloader and returns a configuration carrying ``category_ids``, so
    the instance that performs the download never runs a hierarchy query.
    The configuration still counts as selected by a node, so a set built
    the documented way carries the table its ``SubsetInfo`` refers to.
    A configuration naming no node is not selected by a node.
    """
    from dnndatasets.vision.imagenet1k import (
        ImageNet1KSubsetConfig,
        get_imagenet1k_wordnet_config,
    )

    config = get_imagenet1k_wordnet_config(
        parent_category="animal",
        num_classes=3,
        files_per_category=1,
        selection_mode="sequential",
    )

    assert wordnet.selected_by_node(config.subset_config)
    assert not wordnet.selected_by_node(
        ImageNet1KSubsetConfig(num_categories=3)
    )


def test_a_dataset_carries_the_table_it_was_selected_by(tmp_path, table):
    """A set selected by a node carries the table under ``sourcedata/``,
    with WordNet's licence and a provenance README naming both inputs,
    so the table can be rebuilt from the record alone."""
    written = wordnet.write_wordnet_sourcedata(tmp_path, table)
    directory = tmp_path / "sourcedata" / "wordnet"

    assert written.parent == directory
    present = sorted(path.name for path in directory.iterdir())
    assert present == ["LICENSE", "README.txt", "hierarchy.tsv.gz"]
    licence = (directory / "LICENSE").read_text()
    assert "Princeton" in licence
    assert "WordNet" in licence
    readme = (directory / "README.txt").read_text()
    assert wordnet.WORDNET_VERSION in readme
    assert "imagenet-1k" in readme
    assert "49e2ee26" in readme, "the vendored synsets' revision"
