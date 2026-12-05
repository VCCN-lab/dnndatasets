"""Excluding the individual items another stimulus set already holds.

Two sibling sets drawn from one source can overlap by chance, and a
study reporting them as independent needs them disjoint.
``exclude_existing_dataset`` excludes a previous set's *classes*; the
exclusion tested here removes its individual items. A caller wanting
disjoint siblings at class level and one wanting them at item level
are asking for two things, so the two mechanisms sit side by side.

An item is named by its ``source_ref``, the column every events row
carries, so the list of items to exclude is read out of the previous
set's own events files. A position means nothing against a
moving repository, so the revision the previous set recorded is
compared with the one this download reads, and a difference is
reported.

Seven of the twelve datasets choose their items in one place
(``selection.positions_to_read`` for the two Hub-backed vision sets,
``ecoset.select_entries``, ``video.archive.select_clips``,
``audioset.select_segments``, ``vggsound.select_rows``) and honour an
exclusion. The other five choose items inside the loop that extracts
them, with no list to filter, and refuse the request.
"""

import json

import pytest

from dnndatasets.exclusion import excluded_refs
from dnndatasets.provenance import subset_info
from dnndatasets.selection import positions_to_read


def _write_set(root, refs, revision=None, split="train"):
    """A stimulus set holding those items, as a download leaves it."""
    root.mkdir(parents=True, exist_ok=True)
    rows = ["\t".join(("source_ref", "label"))]
    rows += [f"{ref}\t0" for ref in refs]
    (root / f"events_{split}.tsv").write_text("\n".join(rows) + "\n")
    description = {"Name": "previous"}
    if revision:
        description["SourceVersion"] = {
            "RepoId": "ILSVRC/imagenet-1k",
            "Revision": revision,
        }
    (root / "dataset_description.json").write_text(json.dumps(description))
    return root


def test_every_split_of_the_previous_set_is_read(tmp_path):
    """Items are read from the events file of every split the previous
    set holds."""
    previous = _write_set(tmp_path / "a", ["train:3"], split="train")
    _write_set(previous, ["validation:5"], split="validation")

    assert excluded_refs(previous) == {"train:3", "validation:5"}


def test_a_directory_holding_no_stimulus_set_is_refused(tmp_path):
    """A directory holding no stimulus set raises."""
    empty = tmp_path / "not-a-set"
    empty.mkdir()

    with pytest.raises(ValueError, match="no events"):
        excluded_refs(empty)


def test_a_set_built_from_another_revision_is_reported(tmp_path):
    """A previous set built from another revision is reported, since a
    Hub-backed source_ref is a position in that revision."""
    previous = _write_set(tmp_path / "a", ["train:3"], revision="a" * 40)

    with pytest.warns(UserWarning, match="revision"):
        excluded_refs(previous, revision="b" * 40)


def test_the_same_revision_is_not_reported(tmp_path):
    """A previous set built from the same revision raises no warning."""
    import warnings

    previous = _write_set(tmp_path / "a", ["train:3"], revision="a" * 40)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert excluded_refs(previous, revision="a" * 40) == {"train:3"}


def test_a_previous_set_that_recorded_no_revision_is_not_reported(tmp_path):
    """A previous set with no recorded revision is not reported: the
    datasets fetched from a publisher record none, and their source_ref
    is a filename."""
    import warnings

    previous = _write_set(tmp_path / "a", ["1-137-A-32.wav"])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert excluded_refs(previous) == {"1-137-A-32.wav"}


def test_a_dataset_that_chooses_items_while_reading_refuses(tmp_path):
    """ESC-50 picks its clips inside the loop that extracts them, so
    there is no candidate list to filter and an exclusion raises.
    """
    from dnndatasets.audition.esc50 import Esc50Downloader, Esc50SubsetConfig
    from dnndatasets.base import DownloadConfig

    config = DownloadConfig(
        data_dir=tmp_path,
        subset_config=Esc50SubsetConfig(exclude_items=["1-137-A-32.wav"]),
    )

    with pytest.raises(ValueError, match="cannot exclude"):
        Esc50Downloader(config=config)


def test_a_dataset_that_chooses_items_up_front_accepts(tmp_path):
    """ImageNet-1K settles its items from the label column before
    reading any, so an exclusion has a list to act on."""
    from dnndatasets.base import DownloadConfig
    from dnndatasets.vision.imagenet1k import (
        ImageNet1KDownloader,
        ImageNet1KSubsetConfig,
    )

    config = DownloadConfig(
        data_dir=tmp_path,
        subset_config=ImageNet1KSubsetConfig(exclude_items=["train:3"]),
    )

    assert ImageNet1KDownloader(config=config).honours_item_exclusion


# Datasets that settle a candidate list before reading anything. The
# exclusion is a filter on that list, applied before the quota is
# drawn, so a request for n items still yields n where enough remain.
# ecoset's is tested through its download in test_vision_ecoset.py.

_CLIP_NAMES = [
    "wave/clip_c.avi",
    "wave/clip_d.avi",
    "wave/clip_e.avi",
]


def _segment_rows():
    """Two AudioSet segments of one class."""
    from dnndatasets.audition.audioset import SegmentRow

    return [
        SegmentRow("aaa", 0.0, 10.0, ["/m/1"]),
        SegmentRow("bbb", 20.0, 30.0, ["/m/1"]),
    ]


def _vggsound_rows():
    """Two VGGSound segments of one published class."""
    from dnndatasets.audition.vggsound import VggsoundRow

    return [
        VggsoundRow("aaa", 0.0, "waterfall burbling", "train"),
        VggsoundRow("bbb", 30.0, "waterfall burbling", "train"),
    ]


def test_a_class_still_fills_its_clip_quota():
    """A class still fills its clip quota from the clips that remain."""
    from dnndatasets.video.archive import select_clips

    selected = select_clips(
        _CLIP_NAMES,
        prefix=None,
        clips_per_class=2,
        random_seed=1,
        exclude=["wave/clip_c.avi"],
    )

    assert selected == ["wave/clip_d.avi", "wave/clip_e.avi"]


def test_an_audioset_class_still_fills_its_quota():
    """An AudioSet class still fills its quota from the segments that
    remain."""
    from dnndatasets.audition.audioset import segment_ref, select_segments

    rows = _segment_rows()

    kept = select_segments(
        rows, files_per_category=1, exclude=[segment_ref(rows[0])]
    )

    assert [row.video_id for row in kept] == ["bbb"]


def test_the_audioset_reference_is_the_one_its_events_row_records():
    """The exclusion names an item the way the previous set's events
    file names it, so one expression serves both and they cannot drift
    apart."""
    from dnndatasets.audition.audioset import _event_row, segment_ref

    row = _segment_rows()[0]

    assert _event_row(row, "eval", {})["source_ref"] == segment_ref(row)


def test_a_vggsound_class_still_fills_its_quota():
    """A VGGSound class still fills its quota from the segments that remain."""
    from dnndatasets.audition.vggsound import segment_ref, select_rows

    rows = _vggsound_rows()

    kept = select_rows(
        rows, files_per_category=1, exclude=[segment_ref(rows[0])]
    )

    assert [row.video_id for row in kept] == ["bbb"]


def test_the_vggsound_reference_is_the_one_its_events_row_records():
    """A VGGSound exclusion reference matches the source_ref its events row
    records."""
    from dnndatasets.audition.vggsound import _event_row, segment_ref

    row = _vggsound_rows()[0]

    assert _event_row(row, {row.label: 0})["source_ref"] == segment_ref(row)


def test_the_written_events_hold_none_of_the_previous_sets_items(tmp_path):
    """The whole path for an index-only dataset: a previous set on
    disk, its items read out of its events files, and the events file
    this download writes holding none of them."""
    from dnndatasets.audition.vggsound import (
        VggsoundDownloader,
        VggsoundSubsetConfig,
        segment_ref,
    )
    from dnndatasets.base import DownloadConfig
    from dnndatasets.bids import create_bids_structure

    rows = _vggsound_rows()
    previous = _write_set(tmp_path / "previous", [segment_ref(rows[0])])
    subset = VggsoundSubsetConfig(
        splits=["train"], exclude_items_from=str(previous)
    )
    downloader = VggsoundDownloader(
        config=DownloadConfig(data_dir=tmp_path, subset_config=subset)
    )
    dataset_dir = tmp_path / "new"
    create_bids_structure(dataset_dir, create_stimuli_dir=False)

    downloader._write_events(dataset_dir, rows, subset)

    written = (dataset_dir / "events_train.tsv").read_text()
    assert "bbb" in written
    assert "aaa" not in written


# What an exclusion that leaves nothing has to say.


def test_the_refusal_counts_what_the_exclusion_left():
    """How many candidates remain is what decides whether another
    draw is possible, so it is the number a caller needs, and the
    first class the exclusion emptied is named."""
    labels = ["a"] * 3 + ["b"] * 3

    with pytest.raises(ValueError) as refused:
        positions_to_read(
            labels, ["a", "b"], quota=2, seed=0, exclude=range(6)
        )

    assert "2 of 2" in str(refused.value)
    assert "'a'" in str(refused.value)


def test_a_draw_the_classes_can_fill_is_not_refused():
    """Most draws exclude nothing, and must not be refused. A class
    the source never yielded was absent before anything was excluded,
    which is a different report from one the exclusion emptied."""
    labels = ["a"] * 3 + ["b"] * 3

    ordinary = positions_to_read(labels[1:5], ["a", "b"], quota=2, seed=0)
    never = positions_to_read(
        ["a"] * 3, ["a", "b"], quota=2, seed=0, exclude=[0]
    )

    assert ordinary == {0, 1, 2, 3}
    assert never == {1, 2}


# What a set drawn against another records about it.


def test_the_set_it_was_drawn_against_is_recorded():
    """A set disjoint from another is only reproducible if it says
    which one, and the directory is the reproducible half of that. The
    number of items held out, as counted by the code that read them
    out of the other set, is recorded beside it."""

    class Config:
        """A configuration excluding the items of one previous set."""

        exclude_items_from = "/sets/shared-probe/ds-x"

    record = subset_info(Config(), excluded_items=2500)

    assert record["ExcludedItemsFrom"] == "/sets/shared-probe/ds-x"
    assert record["ExcludedItems"] == 2500


def test_a_set_drawn_against_nothing_records_no_exclusion():
    """Most sets exclude nothing, and a field reading zero would
    suggest an exclusion was applied and matched nothing."""

    class Config:
        """A configuration that excludes nothing."""

        pass

    record = subset_info(Config())

    assert "ExcludedItems" not in record
    assert "ExcludedItemsFrom" not in record


# Drawing against more than one previous set.


def test_items_are_read_out_of_every_set_named(tmp_path):
    """A comparison set spanning two conditions has to be disjoint
    from both of their training sets, and one name cannot say that."""
    first = tmp_path / "animate-train"
    second = tmp_path / "inanimate-train"
    _write_set(first, ["a/1.jpg", "a/2.jpg"])
    _write_set(second, ["b/1.jpg"])

    assert excluded_refs([first, second]) == {"a/1.jpg", "a/2.jpg", "b/1.jpg"}
