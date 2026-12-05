"""Tests for the VGGSound dataset downloader and the index it reads.

VGG distribute ``vggsound.csv`` and no audio: each row names a YouTube
identifier, the start second of a 10-second segment, one label, and the
train/test split. The published file holds 199467 rows over 310 labels
and 161810 distinct identifiers, so a video contributes more than one
segment and the identifier alone does not key a row.

Two properties of the file drive the parsing. Labels contain commas
(``female speech, woman speaking``), so the label field is quoted and
needs a real CSV reader, and the written events use ``;`` to separate
labels so that a label's own comma cannot collide. There is no header
line: the first line is data.
"""

from pathlib import Path

import pytest

from dnndatasets.base import DownloadConfig


def test_vggsound_subset_config_rejects_invalid_split():
    """An unknown or empty split list is refused."""
    from dnndatasets.audition.vggsound import VggsoundSubsetConfig

    with pytest.raises(ValueError, match="split"):
        VggsoundSubsetConfig(splits=["validation"])
    with pytest.raises(ValueError, match="split"):
        VggsoundSubsetConfig(splits=[])


@pytest.mark.integration
@pytest.mark.serial
@pytest.mark.slow
def test_vggsound_download_writes_the_published_index(
    download_dir_with_cleanup,
):
    """The authors publish an index and no audio, so a download writes
    the index with its licence and provenance."""
    from dnndatasets.audition.vggsound import (
        VggsoundDownloader,
        VggsoundSubsetConfig,
    )

    config = DownloadConfig(
        data_dir=str(download_dir_with_cleanup),
        subset_config=VggsoundSubsetConfig(
            splits=["test"],
            num_categories=2,
            files_per_category=2,
            random_seed=0,
        ),
    )
    downloader = VggsoundDownloader(config=config)
    result = downloader.download()

    dataset_dir = Path(result["dataset_dir"])
    assert (dataset_dir / "dataset_description.json").is_file()

    index_dir = dataset_dir / "sourcedata" / "vggsound"
    assert (index_dir / "vggsound.csv").is_file()
    assert (index_dir / "LICENSE").is_file()
    assert (index_dir / "README.txt").is_file()

    events_tsv = dataset_dir / "events_test.tsv"
    assert events_tsv.is_file()

    rows = events_tsv.read_text().strip().splitlines()
    assert len(rows) == 1 + 4  # header + 2 categories x 2 rows
    header = rows[0].split("\t")
    for required in (
        "video_id",
        "start_seconds",
        "category",
        "split",
    ):
        assert required in header

    assert not (dataset_dir / "stimuli").exists()
    assert (
        dataset_dir / "sourcedata" / "citation" / "boilerplate.txt"
    ).is_file()


# Two rows share a video identifier at different start seconds, and two
# labels carry a comma of their own.
_VGGSOUND_CSV = (
    "---g-f_I2yQ,1,people marching,test\n"
    '--9O4XZOge4,30,"female speech, woman speaking",train\n'
    '--9O4XZOge4,90,"male speech, man speaking",train\n'
    "--0PQM4-hqg,30,waterfall burbling,train\n"
)


def test_every_row_and_field_of_the_index_is_read(tmp_path, write_text):
    """The first line is a data row. A label keeps its own comma, the
    start second parses as a float, and each row carries the split it
    is published under. One video contributes several segments, so a
    row is keyed by identifier and start second together."""
    from dnndatasets.audition.vggsound import parse_vggsound_csv

    rows = parse_vggsound_csv(
        write_text(tmp_path / "vggsound.csv", _VGGSOUND_CSV)
    )

    assert len(rows) == 4
    assert rows[0].video_id == "---g-f_I2yQ"
    assert rows[1].label == "female speech, woman speaking"
    assert rows[1].start_seconds == 30.0
    assert rows[2].start_seconds == 90.0
    assert rows[0].split == "test"
    assert rows[1].split == "train"
    keys = {row.key for row in rows}
    assert len(keys) == 4
    assert ("--9O4XZOge4", 30.0) in keys


def test_an_unknown_category_is_refused(tmp_path, write_text):
    """Naming a label the index does not hold raises ValueError."""
    from dnndatasets.audition.vggsound import (
        parse_vggsound_csv,
        select_rows,
    )

    rows = parse_vggsound_csv(
        write_text(tmp_path / "vggsound.csv", _VGGSOUND_CSV)
    )

    with pytest.raises(ValueError, match="not a VGGSound category"):
        select_rows(rows, categories=["trombone solo"])


def test_sourcedata_records_the_licence_and_the_provenance(
    tmp_path, write_text
):
    """The authors grant CC BY 4.0 over the dataset while the clip
    copyright stays with the uploaders, so the licence file has to say
    both. The index is copied into sourcedata byte for byte."""
    from dnndatasets.audition.vggsound import write_vggsound_sourcedata

    index = write_text(tmp_path / "vggsound.csv", _VGGSOUND_CSV)

    directory = write_vggsound_sourcedata(tmp_path, index)

    assert (directory / "vggsound.csv").read_text() == _VGGSOUND_CSV
    licence = (directory / "LICENSE").read_text()
    assert "CC BY 4.0" in licence
    assert "original owners" in licence
    readme = (directory / "README.txt").read_text()
    assert "hche11/VGGSound" in readme
    assert "no audio" in readme.lower()


# A share of a class is only answerable where the class's size is known
# before choosing. The index is read whole, so VGGSound knows it; the
# datasets that select while streaming do not, and refuse a share.
_SHARE_CSV = (
    "a0,0,waterfall burbling,train\n"
    "a1,0,waterfall burbling,train\n"
    "a2,0,waterfall burbling,train\n"
    "a3,0,waterfall burbling,train\n"
    "b0,0,people marching,train\n"
    "b1,0,people marching,train\n"
)


def test_a_share_is_taken_of_each_class_not_of_the_whole_set(
    tmp_path, write_text
):
    """Four rows of one class and two of another, halved, give two and
    one: the share applies per class."""
    from dnndatasets.audition.vggsound import (
        parse_vggsound_csv,
        select_rows,
    )

    rows = parse_vggsound_csv(write_text(tmp_path / "v.csv", _SHARE_CSV))

    kept = select_rows(rows, sample_fraction=0.5)

    per_class = {}
    for row in kept:
        per_class[row.label] = per_class.get(row.label, 0) + 1

    assert per_class == {"waterfall burbling": 2, "people marching": 1}


def test_the_share_counts_only_rows_of_the_kept_splits(tmp_path, write_text):
    """The split filter applies before the share, so the share is
    taken of the rows in the kept splits."""
    from dnndatasets.audition.vggsound import (
        parse_vggsound_csv,
        select_rows,
    )

    csv_text = _SHARE_CSV + (
        "c0,0,waterfall burbling,test\n"
        "c1,0,waterfall burbling,test\n"
        "c2,0,waterfall burbling,test\n"
        "c3,0,waterfall burbling,test\n"
    )
    rows = parse_vggsound_csv(write_text(tmp_path / "v.csv", csv_text))

    kept = select_rows(
        rows,
        splits=["train"],
        categories=["waterfall burbling"],
        sample_fraction=0.5,
    )

    assert len(kept) == 2
