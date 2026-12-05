"""Tests for the AudioSet index downloader.

Google publishes AudioSet in two forms and neither is audio: CSVs of
YouTube identifiers with timestamps and label sets, and 128-dimensional
VGGish embeddings in TensorFlow record files. This downloader fetches
those, writes them under ``sourcedata/`` with their licences, and
records that the media itself is not included.

Three properties of the published files drive the parsing and are
pinned here. The segment CSVs pad every field with a space after the
comma, so the quote that opens the label field is not at the start of
the field and a default ``csv`` dialect splits the label set apart. The
segment counts live only in a comment line, and the file disagrees with
the website. The class vocabulary carries
display names that themselves contain commas.
"""

import numpy as np
import pytest

# Reproduces the published layout: two comment lines carrying the
# counts, a comment line naming the columns, then space-padded rows
# whose final field is a quoted comma-separated label set.
_EVAL_CSV = (
    "# Segments csv created Sun Mar  5 10:54:25 2017\n"
    "# num_ytids=20371, num_segs=20371, num_unique_labels=527, "
    "num_positive_labels=51804\n"
    "# YTID, start_seconds, end_seconds, positive_labels\n"
    '--4gqARaEJE, 0.000, 10.000, "/m/068hy,/m/07q6cd_,/m/0jbk"\n'
    '--BfvyPmVMo, 20.000, 30.000, "/m/03l9g"\n'
)

_CLASS_LABELS_CSV = (
    "index,mid,display_name\n"
    '0,/m/09x0r,"Speech"\n'
    '1,/m/05zppz,"Male speech, man speaking"\n'
    '2,/m/02zsn,"Female speech, woman speaking"\n'
)

_ONTOLOGY_JSON = (
    '[{"id": "/m/0dgw9r", "name": "Human sounds", '
    '"description": "Sounds produced by the human body.", '
    '"citation_uri": "", "positive_examples": [], '
    '"child_ids": ["/m/09l8g", "/m/01w250"], "restrictions": []}]'
)


def test_parse_segments_reads_every_published_field(tmp_path, write_text):
    """Three comment lines precede the data and none become a row; a
    row carries its video identifier and both timestamps; the quoted
    label field survives the space after its comma."""
    from dnndatasets.audition.audioset import parse_segments_csv

    rows = parse_segments_csv(write_text(tmp_path / "eval.csv", _EVAL_CSV))

    assert len(rows) == 2
    assert rows[0].labels == ["/m/068hy", "/m/07q6cd_", "/m/0jbk"]
    assert rows[1].video_id == "--BfvyPmVMo"
    assert rows[1].start_seconds == 20.0
    assert rows[1].end_seconds == 30.0


def test_published_segment_count_comes_from_the_file(tmp_path, write_text):
    """The count lives in a comment, and the file beats the website."""
    from dnndatasets.audition.audioset import published_segment_count

    counted = published_segment_count(
        write_text(tmp_path / "eval.csv", _EVAL_CSV)
    )

    assert counted == 20371


def test_class_labels_keep_the_published_order_and_names(tmp_path, write_text):
    """The class vocabulary keeps the order of the published index, and
    ``Male speech, man speaking`` is one name, not two."""
    from dnndatasets.audition.audioset import parse_class_labels

    labels = parse_class_labels(
        write_text(tmp_path / "classes.csv", _CLASS_LABELS_CSV)
    )

    assert list(labels) == ["/m/09x0r", "/m/05zppz", "/m/02zsn"]
    assert labels["/m/05zppz"] == "Male speech, man speaking"


def test_labels_are_written_semicolon_separated():
    """The events convention, so a display-name comma cannot collide."""
    from dnndatasets.audition.audioset import format_labels

    formatted = format_labels(["Speech", "Male speech, man speaking"])

    assert formatted == "Speech;Male speech, man speaking"


def test_embedding_matrix_stacks_one_frame_per_second():
    """Each frame is 128 quantised bytes; a clip is frames by 128."""
    from dnndatasets.audition.audioset import embedding_matrix

    frames = [bytes(range(128)), bytes(reversed(range(128)))]

    matrix = embedding_matrix(frames)

    assert matrix.shape == (2, 128)
    assert matrix.dtype == np.uint8


def test_embedding_matrix_rejects_a_frame_of_the_wrong_width():
    """A short frame is a corrupt record, not something to pad."""
    from dnndatasets.audition.audioset import embedding_matrix

    with pytest.raises(ValueError, match="128"):
        embedding_matrix([bytes(127)])


def test_reading_features_without_tensorflow_raises(monkeypatch):
    """The gate raises where the dependency is missing and names how
    to install it."""
    from dnndatasets.audition import audioset

    monkeypatch.setattr(
        audioset.importlib.util, "find_spec", lambda name: None
    )

    with pytest.raises(ImportError, match="tensorflow"):
        audioset.require_tensorflow()


def test_sourcedata_carries_the_licence_and_the_provenance(
    tmp_path, write_text
):
    """Same shape as the WordNet table: the published file, its
    licence, and a README naming where it came from. The ontology is
    redistributed under CC BY-SA 4.0, so it is copied verbatim."""
    from dnndatasets.audition.audioset import write_audioset_sourcedata

    directory = write_audioset_sourcedata(
        tmp_path,
        segments={"eval": write_text(tmp_path / "e.csv", _EVAL_CSV)},
        class_labels=write_text(tmp_path / "c.csv", _CLASS_LABELS_CSV),
        ontology=write_text(tmp_path / "o.json", _ONTOLOGY_JSON),
    )

    assert (directory / "eval_segments.csv").is_file()
    assert (directory / "class_labels_indices.csv").is_file()
    assert (directory / "ontology.json").read_text() == _ONTOLOGY_JSON
    assert "CC BY-SA 4.0" in (directory / "LICENSE").read_text()
    readme = (directory / "README.txt").read_text()
    assert "storage.googleapis.com" in readme
    assert "no audio" in readme.lower()


# A segment carries several labels, so the population a share is taken
# of is the rows carrying that label, and a row kept for one label is
# still a row for each of its others.
def _share_rows():
    """Return five segments, one of them carrying two labels."""
    from dnndatasets.audition.audioset import SegmentRow

    return [
        SegmentRow("a", 0.0, 10.0, ["/m/1", "/m/2"]),
        SegmentRow("b", 0.0, 10.0, ["/m/1"]),
        SegmentRow("c", 0.0, 10.0, ["/m/1"]),
        SegmentRow("d", 0.0, 10.0, ["/m/1"]),
        SegmentRow("e", 0.0, 10.0, ["/m/2"]),
    ]


def test_a_share_is_taken_of_the_rows_carrying_each_label():
    """Four rows carry /m/1 and two carry /m/2, so halving gives those
    labels two and one, and a kept row keeps its full label set."""
    from dnndatasets.audition.audioset import select_segments

    kept = select_segments(_share_rows(), sample_fraction=0.5)

    assert [row.video_id for row in kept] == ["a", "b"]
    assert kept[0].labels == ["/m/1", "/m/2"]
