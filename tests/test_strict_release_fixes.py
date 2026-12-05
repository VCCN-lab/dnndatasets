"""Stimulus counts, DigiFace-1M72 identity draws and VGGSound progress.

A set written without splits records its stimuli in ``events.tsv``,
and its count reads that file. A DigiFace-1M72 request draws its
identities in the mode its subset configuration names, under its
seed, and the identities it draws are held by the archives it fetches.
The downloader's own ``selection_mode`` is the mode of the subset
configuration it builds from a terse selection. Fetching the VGGSound
index shows a progress bar only when the configuration asks for one.
"""

import pytest

from dnndatasets.base import DownloadConfig
from dnndatasets.bids import count_stimuli
from dnndatasets.vision.digiface1m72 import (
    DigiFace1M72Downloader,
    DigiFace1M72SubsetConfig,
)

# Counting a set written without splits.


def _write_events(root, name, rows):
    """Write an events file called ``name`` with a header and ``rows``
    stimuli."""
    lines = ["stim_file"] + [
        f"stimuli/item_{index:04d}.jpg" for index in range(rows)
    ]
    (root / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_a_set_recorded_in_events_tsv_counts_its_rows(tmp_path):
    """A set whose only events file is ``events.tsv`` counts its rows,
    headers aside."""
    _write_events(tmp_path, "events.tsv", 4)

    assert count_stimuli(tmp_path) == 4


def test_a_set_holding_both_combined_files_is_not_counted(tmp_path):
    """``events_all.tsv`` beside ``events.tsv`` name the same combined
    split, so counting the set raises, naming ``events.tsv``."""
    _write_events(tmp_path, "events.tsv", 4)
    _write_events(tmp_path, "events_all.tsv", 4)

    with pytest.raises(ValueError, match="events.tsv"):
        count_stimuli(tmp_path)


# DigiFace-1M72 identity draws.


def _quiet():
    """A download configuration with verbose output off."""
    return DownloadConfig(verbose=False)


@pytest.fixture
def downloader():
    """A quiet DigiFace-1M72 downloader with no selection of its own."""
    return DigiFace1M72Downloader(config=_quiet())


def _config(mode, seed, **fields):
    """A DigiFace-1M72 subset configuration in ``mode`` under ``seed``."""
    return DigiFace1M72SubsetConfig(
        selection_mode=mode, random_seed=seed, **fields
    )


def test_random_mode_draws_named_identities_under_the_seed(downloader):
    """In the configuration's random mode, one seed draws the same
    identities from the named subset twice, and another seed draws
    others."""
    fields = {"digiface72_subsets": [1], "num_identities": 3}

    first = downloader._select_target_identities(
        _config("random", 1, **fields)
    )
    again = downloader._select_target_identities(
        _config("random", 1, **fields)
    )
    other = downloader._select_target_identities(
        _config("random", 2, **fields)
    )

    assert first == again
    assert first != other, (
        "three identities drawn from two thousand twice over match only "
        "if the seed is not reaching the draw"
    )
    assert len(first) == 3
    assert first <= set(range(2000))


def test_sequential_mode_takes_the_first_named_identities():
    """The configuration's sequential mode takes the first identities
    of the named subsets, whatever mode the downloader was built
    with."""
    built_random = DigiFace1M72Downloader(
        subset_spec=3,
        digiface72_subsets=[1],
        selection_mode="random",
        config=_quiet(),
    )
    config = _config(
        "sequential", 5, digiface72_subsets=[1, 2], num_identities=3
    )

    assert built_random._select_target_identities(config) == {0, 1, 2}


def test_replacements_follow_the_configuration_mode(downloader):
    """Identities replacing held-out ones are drawn under the seed in
    random mode, and are the lowest available in sequential mode."""
    fields = {"digiface72_subsets": [1, 2], "num_identities": 3}
    held_out = list(range(2000))
    drawn = {}
    for mode, seed in (("random", 1), ("random", 2), ("sequential", 1)):
        config = _config(mode, seed, **fields)
        config._exclude_identity_ids = held_out
        drawn[mode, seed] = downloader._select_target_identities(config)

    assert drawn["random", 1] != drawn["random", 2]
    for identities in drawn.values():
        assert len(identities) == 3
        assert identities <= set(range(2000, 4000))
    assert drawn["sequential", 1] == {2000, 2001, 2002}


# The downloader's ``selection_mode`` and a terse selection.


def test_a_terse_selection_is_sequential_by_default():
    """A subset configuration built from ``subset_spec`` and the
    subsets keyword is sequential when the downloader names no mode,
    and takes the first identities of the first named subset."""
    terse = DigiFace1M72Downloader(
        subset_spec=3, digiface72_subsets=[2, 4], config=_quiet()
    )
    subset_config = terse.config.subset_config

    assert subset_config.selection_mode == "sequential"
    assert terse._select_target_identities(subset_config) == {
        2000,
        2001,
        2002,
    }


def test_a_terse_selection_carries_the_downloader_mode(downloader):
    """A downloader built with ``selection_mode="random"`` and a terse
    selection draws what the equivalent random subset configuration
    draws."""
    terse = DigiFace1M72Downloader(
        subset_spec=3,
        digiface72_subsets=[2, 4],
        selection_mode="random",
        config=_quiet(),
    )
    subset_config = terse.config.subset_config
    equivalent = DigiFace1M72SubsetConfig(
        digiface72_subsets=[2, 4],
        num_identities=3,
        selection_mode="random",
        random_seed=subset_config.random_seed,
    )

    assert subset_config.selection_mode == "random"
    assert terse._select_target_identities(subset_config) == (
        downloader._select_target_identities(equivalent)
    )


def test_a_mode_disagreeing_with_the_subset_configuration_is_refused():
    """A downloader mode given beside a subset configuration naming
    another mode raises, naming ``selection_mode``."""
    config = DownloadConfig(
        subset_config=DigiFace1M72SubsetConfig(selection_mode="random"),
        verbose=False,
    )

    with pytest.raises(ValueError, match="selection_mode"):
        DigiFace1M72Downloader(config=config, selection_mode="sequential")


def test_a_mode_agreeing_with_the_subset_configuration_is_accepted():
    """A downloader mode naming the subset configuration's own mode is
    accepted, and the configuration keeps it."""
    config = DownloadConfig(
        subset_config=DigiFace1M72SubsetConfig(selection_mode="random"),
        verbose=False,
    )

    built = DigiFace1M72Downloader(config=config, selection_mode="random")

    assert built.config.subset_config.selection_mode == "random"


# The identities drawn are the identities fetched.


def _held_by_fetched_archives(built):
    """The identities the archives a downloader fetches hold."""
    ranges = built.get_subset_ranges()
    numbers = {url: number for number, url in built.get_subset_urls().items()}
    held = set()
    for url in built.get_download_urls():
        start, end = ranges[numbers[url]]
        held.update(range(start, end + 1))
    return held


@pytest.mark.parametrize(
    "mode, seed, fields, held_out",
    [
        pytest.param(
            "random",
            7,
            {"digiface72_subsets": [1, 2], "num_identities": 10},
            (),
            id="named-1-2-random-seed-7",
        ),
        pytest.param(
            "random",
            8,
            {"digiface72_subsets": [1, 2], "num_identities": 10},
            (),
            id="named-1-2-random-seed-8",
        ),
        pytest.param(
            "random",
            1,
            {"digiface72_subsets": [1, 2, 3], "num_identities": 50},
            (),
            id="named-1-2-3-random-seed-1",
        ),
        pytest.param(
            "sequential",
            7,
            {"digiface72_subsets": [1, 2], "num_identities": 10},
            (),
            id="named-1-2-sequential",
        ),
        pytest.param(
            "random",
            11,
            {"num_identities": 5},
            (),
            id="count-alone-random-seed-11",
        ),
        pytest.param(
            "sequential",
            11,
            {"num_identities": 5},
            (),
            id="count-alone-sequential",
        ),
        pytest.param(
            "sequential",
            11,
            {"num_identities": 500},
            tuple(range(1900)),
            id="count-alone-held-out-sequential",
        ),
        pytest.param(
            "random",
            11,
            {"num_identities": 500},
            tuple(range(1900)),
            id="count-alone-held-out-random",
        ),
    ],
)
def test_the_identities_drawn_are_held_by_the_archives_fetched(
    mode, seed, fields, held_out
):
    """Every identity a request selects is held by an archive the same
    request fetches, and the request selects as many as it asks for,
    none of them held out."""
    config = _config(mode, seed, **fields)
    config._exclude_identity_ids = list(held_out)
    built = DigiFace1M72Downloader(
        config=DownloadConfig(subset_config=config, verbose=False)
    )

    selected = built._select_target_identities(config)

    assert len(selected) == fields["num_identities"]
    assert not selected & set(held_out)
    assert selected <= _held_by_fetched_archives(built), (
        f"identities {sorted(selected - _held_by_fetched_archives(built))}"
        f" are in no archive fetched"
    )


# The VGGSound index and the progress bar.


@pytest.mark.parametrize("shown", [True, False])
def test_fetching_the_vggsound_index_shows_progress_as_configured(
    tmp_path, monkeypatch, shown
):
    """The index is fetched with a progress bar exactly when
    ``show_progress`` asks for one."""
    from dnndatasets.audition import vggsound

    passed = []

    def fetch(url, filepath, show_progress=True, **kwargs):
        """Record ``show_progress`` and write an empty index."""
        passed.append(show_progress)
        filepath.write_text("", encoding="utf-8")
        return True

    monkeypatch.setattr(vggsound, "download_file_with_progress", fetch)
    downloader = vggsound.VggsoundDownloader(
        config=DownloadConfig(
            data_dir=tmp_path, show_progress=shown, verbose=False
        )
    )

    downloader._fetch_index(tmp_path)

    assert passed == [shown]
