"""Tests for the FSD50K dataset downloader.

FSD50K is multi-label: 51,197 Freesound clips over 200 AudioSet-ontology
classes, each clip carrying one or more labels. The ground truth ships as
CSVs whose ``labels`` field is comma-separated and quoted; ``dev.csv``
adds a ``split`` column. These cover reading the split column and the
vocabulary, and merging the split audio archive. The conversion of the
label field to the ``;``-separated events value is covered in
``test_multilabel_layout.py``.
"""

import pytest

_EVAL_CSV = (
    "fname,labels,mids\n"
    '37199,"Electric_guitar,Guitar,Music","/m/02sgy,/m/0342h,/m/04rlf"\n'
    '12345,"Bark","/m/05tny_"\n'
)

_DEV_CSV = (
    "fname,labels,mids,split\n"
    '64760,"Crash_cymbal,Cymbal","/m/0239kh,/m/02md_2",train\n'
    '21231,"Chatter,Speech","/m/07rkbfh,/m/09x0r",val\n'
)

_VOCABULARY_CSV = (
    "0,Accelerating_and_revving_and_vroom,/m/07q2z82\n"
    "1,Accordion,/m/0mkg\n"
    "2,Acoustic_guitar,/m/042v_gx\n"
)


def test_parse_ground_truth_reads_the_dev_split_column(tmp_path, write_text):
    """dev.csv carries a fourth column that eval.csv does not."""
    from dnndatasets.audition.fsd50k import _parse_ground_truth

    csv_path = write_text(tmp_path / "dev.csv", _DEV_CSV)

    parsed = _parse_ground_truth(csv_path, with_split=True)

    assert parsed["64760"]["split"] == "train"
    assert parsed["21231"]["labels"] == ["Chatter", "Speech"]


def test_vocabulary_becomes_a_contiguous_label_mapping(tmp_path, write_text):
    """The vocabulary keeps the published index order, which is the
    label_mapping a subset must not re-derive, and maps each label to
    its zero-based index."""
    from dnndatasets.audition.fsd50k import (
        _parse_vocabulary,
        _vocabulary_to_label_mapping,
    )

    csv_path = write_text(tmp_path / "vocabulary.csv", _VOCABULARY_CSV)

    vocabulary = _parse_vocabulary(csv_path)
    mapping = _vocabulary_to_label_mapping(vocabulary)

    assert vocabulary == [
        "Accelerating_and_revving_and_vroom",
        "Accordion",
        "Acoustic_guitar",
    ]
    assert mapping["Accelerating_and_revving_and_vroom"] == 0
    assert mapping["Acoustic_guitar"] == 2


def test_merge_split_archive_runs_zip_s0(tmp_path, monkeypatch):
    """The .z01-.z05 parts are merged by `zip -s 0`, not zipfile."""
    from dnndatasets.audition import fsd50k

    recorded = {}

    def _fake_run(command, **kwargs):
        """Record the command and write an empty archive as zip would."""
        recorded["command"] = command
        (tmp_path / "unsplit.zip").write_bytes(b"PK\x05\x06" + b"\0" * 18)

        class _Completed:
            """Stand in for a successful completed process."""

            returncode = 0
            stdout = ""
            stderr = ""

        return _Completed()

    monkeypatch.setattr(fsd50k.shutil, "which", lambda _: "/usr/bin/zip")
    monkeypatch.setattr(fsd50k.subprocess, "run", _fake_run)

    first = tmp_path / "FSD50K.eval_audio.zip"
    first.write_bytes(b"")
    fsd50k._merge_split_archive(first, tmp_path / "unsplit.zip")

    assert recorded["command"][:4] == ["zip", "-s", "0", str(first)]
    assert "--out" in recorded["command"]


def test_merge_split_archive_names_the_missing_zip_binary(
    tmp_path, monkeypatch
):
    """Merging without a zip binary raises an error naming zip."""
    from dnndatasets.audition import fsd50k

    monkeypatch.setattr(fsd50k.shutil, "which", lambda _: None)

    with pytest.raises(RuntimeError, match="zip"):
        fsd50k._merge_split_archive(
            tmp_path / "FSD50K.eval_audio.zip", tmp_path / "unsplit.zip"
        )
