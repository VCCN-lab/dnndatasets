"""Tests for split discovery, CLI flag checks and the WordNet corpus check.

The loader lists a split for every events file a set holds, whatever
the split is called, and reads the combined split from either name it
is written under. The download command refuses a flag the chosen
dataset does not read, refuses an explicit count of 0, and passes a
split to a dataset on the generic path only when one is asked for.
The WordNet corpus is looked up on the local nltk search path, and is
fetched only when it is absent there.

Every test runs offline: sets are built on ``tmp_path``, the
downloaders are replaced, and nltk's network access is refused.
"""

import json
import re

import pandas as pd
import pytest

from dnndatasets.data_loaders import DNNDatasetLoader

#: Datasets the command builds a downloader for itself. FSD50K,
#: VGGSound and Food-101, the other three, are run through their
#: builders in test_cli_download.py, and the generic path, which every
#: other dataset takes, in
#: test_the_generic_path_passes_no_split_unless_asked.
_BUILT_BY_THE_COMMAND = (
    "digiface1m72",
    "imagenet1k",
    "esc50",
    "natural-sounds-165",
    "audioset",
)

#: Downloader classes the CLI builders import from ``dnndatasets.api``.
_DOWNLOADER_CLASSES = (
    "DigiFace1M72Downloader",
    "ImageNet1KDownloader",
    "Food101Downloader",
    "Esc50Downloader",
    "Fsd50kDownloader",
    "VggsoundDownloader",
    "AudioSetDownloader",
    "NaturalSounds165Downloader",
)


@pytest.fixture
def make_set(tmp_path):
    """Return a function that writes a set holding the named events files.

    Each events file holds two rows whose ``stim_file`` names the file
    it was written to, so a test can tell which file was read.
    """

    def _make(*events_names):
        """Write the description and ``events_names`` under one set."""
        root = tmp_path / "ds-tiny"
        root.mkdir()
        (root / "dataset_description.json").write_text(
            json.dumps({"Name": "tiny", "BIDSVersion": "1.10.0"})
        )
        for name in events_names:
            pd.DataFrame(
                {
                    "stim_file": [f"stimuli/{name}-{i}.png" for i in (0, 1)],
                    "label": ["a", "b"],
                }
            ).to_csv(root / name, sep="\t", index=False)
        return root

    return _make


def test_available_splits_lists_every_events_file(make_set):
    """Every ``events_<split>.tsv`` names a split, whatever it is called."""
    root = make_set("events_train.tsv", "events_fold-1.tsv", "events_dev.tsv")

    splits = DNNDatasetLoader(root).info.available_splits

    assert sorted(splits) == ["dev", "fold-1", "train"]


@pytest.mark.parametrize("name", ["events_all.tsv", "events.tsv"])
def test_the_combined_split_is_read_under_either_name(make_set, name):
    """A set holding ``events_all.tsv`` or ``events.tsv`` lists 'all' once,
    and the split 'all', or no split, reads that file."""
    loader = DNNDatasetLoader(make_set(name))

    assert loader.info.available_splits == ["all"]
    for split in ("all", None):
        events = loader.load_events(split, force_reload=True)
        assert events["stim_file"].str.startswith(f"stimuli/{name}").all()


def test_a_named_split_reads_its_own_events_file(make_set):
    """``load_events('fold-1')`` reads ``events_fold-1.tsv``."""
    loader = DNNDatasetLoader(
        make_set("events_fold-1.tsv", "events_fold-2.tsv")
    )

    events = loader.load_events("fold-1")

    assert list(events["stim_file"]) == [
        "stimuli/events_fold-1.tsv-0.png",
        "stimuli/events_fold-1.tsv-1.png",
    ]


def test_both_names_of_the_combined_split_are_refused(make_set):
    """A set holding ``events_all.tsv`` and ``events.tsv`` raises on 'all',
    naming both files."""
    root = make_set("events_all.tsv", "events.tsv")

    with pytest.raises(ValueError) as raised:
        DNNDatasetLoader(root).load_events("all")

    raised.match(re.escape("events_all.tsv"))
    raised.match(re.escape("events.tsv"))


@pytest.mark.parametrize("method", ["get_image_paths"])
@pytest.mark.parametrize(
    "names, listed",
    [
        pytest.param(["events_all.tsv"], "['all']", id="all"),
    ],
)
def test_the_default_split_names_the_available_splits(
    make_set, method, names, listed
):
    """Without a train split, the default split raises and names the
    splits the set holds. The raise is in the loader's events file
    lookup, which every method that takes a split reads through."""
    loader = DNNDatasetLoader(make_set(*names))

    with pytest.raises(FileNotFoundError, match=re.escape(listed)):
        getattr(loader, method)()


@pytest.fixture
def captured(monkeypatch, tmp_path):
    """Replace every downloader and record the config it is given.

    The replacement reports the dataset as present, so the command
    returns before anything is downloaded.
    """
    import dnndatasets.api as api

    record = {}

    class _Recorder:
        """Downloader stand-in that records its config."""

        def __init__(self, config=None):
            """Record the config the command passes."""
            record["config"] = config

        def get_dataset_dir(self):
            """Return a directory under the test's temporary path."""
            return tmp_path / "ds-recorded"

        def is_downloaded(self):
            """Report the dataset as already downloaded."""
            return True

        def is_complete(self):
            """Report the dataset on disk as complete."""
            return True

    def _factory(name, config=None):
        """Return the stand-in for any registered name."""
        return _Recorder(config=config)

    for name in _DOWNLOADER_CLASSES:
        monkeypatch.setattr(api, name, _Recorder, raising=False)
    monkeypatch.setattr(api, "create_dataset_downloader", _factory)
    return record


def _download(arguments):
    """Parse ``download`` with ``arguments`` and run the command."""
    from dnndatasets.cli.main import cmd_download, create_parser

    args = create_parser().parse_args(["download", *arguments])
    return cmd_download(args)


@pytest.mark.parametrize(
    "dataset, flag, value",
    [
        ("esc50", "--n-ids", "5"),
    ],
)
def test_a_flag_the_dataset_does_not_read_is_refused(
    captured, dataset, flag, value
):
    """A flag given for a dataset that does not read it raises, naming the
    flag and the dataset. Every dataset is checked by one helper against
    its entry in the table of flags each dataset reads."""
    arguments = [dataset, flag] + ([value] if value is not None else [])

    with pytest.raises(ValueError) as raised:
        _download(arguments)

    raised.match(re.escape(flag))
    raised.match(re.escape(dataset))


@pytest.mark.parametrize("dataset", _BUILT_BY_THE_COMMAND)
def test_flags_left_at_their_defaults_are_accepted(captured, dataset):
    """A download that gives no flags succeeds for each dataset the
    command builds a downloader for."""
    assert _download([dataset]) == 0


@pytest.mark.parametrize(
    "arguments",
    [
        [
            "esc50",
            "--folds",
            "1,2",
            "--n-per-category",
            "3",
            "--random-seed",
            "7",
        ],
        [
            "natural-sounds-165",
            "--supercategories",
            "Music",
            "--files-per-supercategory",
            "2",
        ],
        ["things", "--categories", "aardvark", "--n-per-category", "2"],
        [
            "digiface1m72",
            "--subsets",
            "1",
            "--n-ids",
            "10",
            "--files-per-identity",
            "3",
        ],
    ],
)
def test_flags_the_dataset_reads_are_accepted(captured, arguments):
    """Flags the chosen dataset reads are accepted together."""
    assert _download(arguments) == 0


@pytest.mark.parametrize(
    "dataset, flag",
    [
        ("digiface1m72", "--n-ids"),
    ],
)
def test_an_explicit_count_of_zero_is_refused(captured, dataset, flag):
    """A count of 0 given on the command line raises, naming the flag.
    One check runs over every flag that counts something."""
    with pytest.raises(ValueError, match=re.escape(flag)):
        _download([dataset, flag, "0"])


def test_the_generic_path_passes_no_split_unless_asked(captured):
    """Without --splits, a dataset on the generic path is given no split,
    so its own default stands."""
    assert _download(["things"]) == 0

    subset = captured["config"].subset_config
    assert getattr(subset, "split", None) is None
    assert getattr(subset, "splits", None) is None


def test_the_generic_path_passes_a_split_that_is_asked_for(captured):
    """--splits on the generic path reaches the subset config."""
    assert _download(["ecoset", "--splits", "test"]) == 0

    assert captured["config"].subset_config.splits == ["test"]


@pytest.fixture
def offline_nltk(monkeypatch, tmp_path):
    """Refuse nltk's network access and record what it is asked to fetch.

    The nltk search path is a single empty directory under
    ``tmp_path``, returned with the list of recorded downloads.
    """
    import nltk
    import nltk.downloader

    def _refuse(*args, **kwargs):
        """Fail the test when nltk opens a URL."""
        raise AssertionError(f"nltk opened {args[:1]}")

    fetched = []

    def _record(*args, **kwargs):
        """Record a requested download and report it as done."""
        fetched.append(args[0] if args else kwargs.get("info_or_id"))
        return True

    search = tmp_path / "nltk_data"
    search.mkdir()
    monkeypatch.setattr(nltk.downloader, "urlopen", _refuse)
    monkeypatch.setattr(nltk, "download", _record)
    monkeypatch.setattr(nltk.data, "path", [str(search)])
    return search, fetched


def _install_directory(search):
    """Place an unpacked WordNet corpus under ``search``."""
    corpus = search / "corpora" / "wordnet"
    corpus.mkdir(parents=True)
    (corpus / "lexnames").write_text("00\tadj.all\t3\n")


@pytest.mark.parametrize("install", [_install_directory])
def test_an_installed_corpus_is_used_without_the_network(
    offline_nltk, install
):
    """A WordNet corpus on the nltk search path is used as it is: nothing
    is fetched and no URL is opened."""
    from dnndatasets.vision import wordnet

    search, fetched = offline_nltk
    install(search)

    wordnet._corpus()

    assert fetched == []


def test_an_absent_corpus_is_fetched_once(offline_nltk):
    """Without a WordNet corpus on the search path, WordNet is fetched,
    and no URL is opened to decide that."""
    from dnndatasets.vision import wordnet

    _, fetched = offline_nltk

    wordnet._corpus()

    assert fetched == ["wordnet"]
