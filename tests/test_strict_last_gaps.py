"""Selections, names and command-line flags checked before release.

A Natural-Sounds-165 configuration refuses ``categories`` and
``files_per_category``, naming its own fields, while a generic
configuration still reaches it under the new names. A DigiFace-1M72
request for several splits without ``split_ratios`` is refused before
any archive is fetched or any directory created. The command line
passes ``--files-per-identity`` to DigiFace-1M5, ``--auth-token`` to
ImageNet-1K and refuses both elsewhere, and refuses any explicitly
given ``--random-seed`` for Natural-Sounds-165. An AudioSet name
carries its categories and sample fraction. A DigiFace-1M5 download
refuses to overwrite an existing set. A seeded category draw leaves
the global ``random`` state as it found it and selects what it
selected before. ESC-50 declares its five folds without changing its
directory names. A DigiFace directory names the splits it cuts, and
every multi-split name joins its splits with ``+`` in request order.
The ImageNet-1K revision is resolved with the configured token. The
DigiFace-1M72 configuration helper names subset 1 when no subset is
given, so a small count fetches one archive.

No test reaches the network: every module that imported the archive
download helper by name has it replaced, and every directory is under
``tmp_path``.
"""

import random
from types import SimpleNamespace

import pytest

from dnndatasets import sources, utils
from dnndatasets.audition.audioset import (
    AudioSetDownloader,
    AudioSetSubsetConfig,
)
from dnndatasets.audition.esc50 import Esc50Downloader, Esc50SubsetConfig
from dnndatasets.audition.fsd50k import Fsd50kDownloader, Fsd50kSubsetConfig
from dnndatasets.audition.natural_sounds_165 import (
    NaturalSounds165Downloader,
    NaturalSounds165SubsetConfig,
)
from dnndatasets.audition.vggsound import (
    VggsoundDownloader,
    VggsoundSubsetConfig,
)
from dnndatasets.base import DownloadConfig, SubsetConfig
from dnndatasets.video.hmdb51 import Hmdb51Downloader
from dnndatasets.vision import digiface1m5, digiface1m72, food101, imagenet1k
from dnndatasets.vision.digiface1m5 import (
    DigiFace1M5Downloader,
    DigiFace1M5SubsetConfig,
)
from dnndatasets.vision.digiface1m72 import (
    DigiFace1M72Downloader,
    DigiFace1M72SubsetConfig,
    get_digiface1m72_config,
)
from dnndatasets.vision.digiface_base import BaseDigiFaceDownloader
from dnndatasets.vision.ecoset import EcosetDownloader, EcosetSubsetConfig
from dnndatasets.vision.food101 import Food101Downloader, Food101SubsetConfig
from dnndatasets.vision.imagenet1k import (
    ImageNet1KDownloader,
    ImageNet1KSubsetConfig,
)
from dnndatasets.vision.things import ThingsDownloader

SPEECH = "/m/09x0r"
MUSIC = "/m/04rlf"
TOKEN = "hf_lastgapsTOKENvalue"
ESC50_FOLDS = ["fold-1", "fold-2", "fold-3", "fold-4", "fold-5"]
RATIOS = {"train": 0.8, "test": 0.2}


class _Stopped(Exception):
    """Raised by a stand-in fetch to end a download once it is reached."""


@pytest.fixture
def fetches(monkeypatch):
    """Replace every route to a DigiFace archive download.

    The helper is replaced in ``dnndatasets.utils`` and in each module
    that imported it by name, and the archive fetch itself is
    replaced. Each stand-in records the call and raises
    :class:`_Stopped`. Returns the list of recorded calls.
    """
    calls = []

    def stopped(*args, **kwargs):
        """Record the call and stop the download."""
        calls.append(args)
        raise _Stopped()

    monkeypatch.setattr(utils, "download_file_with_progress", stopped)
    for module in (digiface1m5, digiface1m72):
        monkeypatch.setattr(
            module, "download_file_with_progress", stopped, raising=False
        )
    monkeypatch.setattr(BaseDigiFaceDownloader, "_fetch_archives", stopped)
    return calls


def _config(tmp_path, subset_config=None, **fields):
    """A download configuration writing only under ``tmp_path``."""
    return DownloadConfig(
        data_dir=str(tmp_path / "data"),
        cache_dir=str(tmp_path / "cache"),
        subset_config=subset_config,
        verbose=False,
        **fields,
    )


def _dir_name(tmp_path, downloader_class, subset_config=None):
    """The directory name a downloader gives a selection."""
    downloader = downloader_class(config=_config(tmp_path, subset_config))
    return downloader.get_dataset_dir().name


def _dataset_dirs(tmp_path):
    """The dataset directories written under the data directory."""
    data_dir = tmp_path / "data"
    if not data_dir.is_dir():
        return []
    return sorted(path.name for path in data_dir.glob("ds-*"))


def _parse(arguments):
    """Parse a ``download`` command line."""
    from dnndatasets.cli.main import create_parser

    return create_parser().parse_args(["download", *arguments])


def _run(arguments):
    """Run ``download`` on ``arguments`` and return its exit code."""
    from dnndatasets.cli.main import cmd_download

    return cmd_download(_parse(arguments))


_STUBBED = (
    "AudioSetDownloader",
    "DigiFace1M5Downloader",
    "DigiFace1M72Downloader",
    "Esc50Downloader",
    "Food101Downloader",
    "Fsd50kDownloader",
    "ImageNet1KDownloader",
    "NaturalSounds165Downloader",
    "VggsoundDownloader",
)


@pytest.fixture
def captured(monkeypatch, tmp_path):
    """Replace every downloader the command can build, and capture the
    configuration it is given.

    The stand-in reports the dataset as present, so the command
    returns before any download.
    """
    import dnndatasets.api as api

    seen = {}

    class _Present:
        """Downloader stand-in that reports its dataset as present."""

        def __init__(self, config=None, **kwargs):
            """Record the configuration the command passes."""
            seen["config"] = config

        def get_dataset_dir(self):
            """Return a directory under the test's temporary path."""
            return tmp_path / "ds-present"

        def is_downloaded(self):
            """Report the dataset as downloaded."""
            return True

        def is_complete(self):
            """Report the dataset as complete."""
            return True

    for name in _STUBBED:
        monkeypatch.setattr(api, name, _Present, raising=False)
    monkeypatch.setattr(
        api,
        "create_dataset_downloader",
        lambda name, config=None: _Present(config=config),
    )
    return seen


def _captured_config(captured, tmp_path, arguments):
    """Run the command on ``arguments`` and return the configuration
    the downloader was given."""
    out = ["-o", str(tmp_path / "data"), "--cache-dir", str(tmp_path / "c")]
    assert _run([*arguments, *out]) == 0
    return captured["config"]


# 1. Natural-Sounds-165's own configuration.


def test_ns165_configuration_refuses_categories():
    """``categories`` is not read by Natural-Sounds-165, so giving it
    raises, naming ``supercategories``."""
    with pytest.raises(ValueError, match=r"\bsupercategories\b"):
        NaturalSounds165SubsetConfig(categories=["Music"])


def test_ns165_configuration_refuses_files_per_category():
    """``files_per_category`` is not read by Natural-Sounds-165, so
    giving it raises, naming ``files_per_supercategory``."""
    with pytest.raises(ValueError, match=r"\bfiles_per_supercategory\b"):
        NaturalSounds165SubsetConfig(files_per_category=2)


def test_a_generic_configuration_reaches_ns165_under_its_own_fields(
    tmp_path, readable_name
):
    """A generic ``categories`` and ``files_per_category`` arrive as
    ``supercategories`` and ``files_per_supercategory``, and nothing
    is left under the generic names."""
    subset_config = SubsetConfig(categories=["Music"], files_per_category=1)
    downloader = NaturalSounds165Downloader(
        config=_config(tmp_path, subset_config)
    )

    own = downloader.own_subset_config()

    assert own.supercategories == ["Music"]
    assert own.files_per_supercategory == 1
    assert getattr(own, "categories", None) is None
    assert getattr(own, "files_per_category", None) is None
    assert readable_name(downloader.get_dataset_dir()) == (
        "ds-natural-sounds-165_super-1_fps-1"
    )


def test_the_command_line_selects_ns165_supercategories(
    monkeypatch, tmp_path, readable_name
):
    """``--supercategories`` and ``--files-per-supercategory`` reach
    the Natural-Sounds-165 configuration, and the download starts."""
    seen = {}

    def download(self, *args, **kwargs):
        """Record the configuration and stop before any fetch."""
        seen["subset"] = self.own_subset_config()
        seen["name"] = self.get_dataset_dir().name
        return {"dataset_dir": str(tmp_path / "data" / seen["name"])}

    monkeypatch.setattr(NaturalSounds165Downloader, "download", download)

    assert (
        _run(
            [
                "natural-sounds-165",
                "--supercategories",
                "Music",
                "--files-per-supercategory",
                "1",
                "-o",
                str(tmp_path / "data"),
                "--cache-dir",
                str(tmp_path / "c"),
            ]
        )
        == 0
    )
    assert seen["subset"].supercategories == ["Music"]
    assert seen["subset"].files_per_supercategory == 1
    assert readable_name(seen["name"]) == "ds-natural-sounds-165_super-1_fps-1"


# 2. DigiFace-1M72 several splits without split_ratios.


def _digiface72_splits(tmp_path, split_ratios=None):
    """A DigiFace-1M72 downloader cutting two splits."""
    subset_config = DigiFace1M72SubsetConfig(
        num_identities=10,
        splits=["train", "test"],
        split_ratios=split_ratios,
    )
    return DigiFace1M72Downloader(config=_config(tmp_path, subset_config))


def test_digiface72_splits_without_ratios_are_refused_before_a_fetch(
    tmp_path, fetches
):
    """Two splits and no ``split_ratios`` raise, naming
    ``split_ratios``, before any archive is fetched or any dataset
    directory is created."""
    downloader = _digiface72_splits(tmp_path)

    with pytest.raises(ValueError, match="split_ratios"):
        downloader.download()
    assert fetches == []
    assert _dataset_dirs(tmp_path) == []


def test_digiface72_splits_without_ratios_choose_no_archive(tmp_path):
    """The refusal is reached when the archives are chosen."""
    with pytest.raises(ValueError, match="split_ratios"):
        _digiface72_splits(tmp_path).get_download_urls()


def test_digiface72_splits_with_ratios_choose_archives(tmp_path):
    """With ``split_ratios`` the archives are chosen."""
    assert _digiface72_splits(tmp_path, RATIOS).get_download_urls()


# 3. DigiFace-1M5 images per identity on the command line.


def test_files_per_identity_reaches_digiface1m5(captured, tmp_path):
    """``--files-per-identity 3`` arrives as ``files_per_category``."""
    config = _captured_config(
        captured, tmp_path, ["digiface1m5", "--files-per-identity", "3"]
    )

    assert config.subset_config.files_per_category == 3


def test_files_per_identity_beyond_five_is_refused_for_digiface1m5(
    tmp_path, fetches
):
    """Six images per identity exceed the five DigiFace-1M5 holds, and
    the command raises before any fetch or dataset directory."""
    with pytest.raises(ValueError, match="exceeds"):
        _run(
            [
                "digiface1m5",
                "--files-per-identity",
                "6",
                "-o",
                str(tmp_path / "data"),
                "--cache-dir",
                str(tmp_path / "cache"),
            ]
        )
    assert fetches == []
    assert _dataset_dirs(tmp_path) == []


# 4. AudioSet directory names.


@pytest.mark.parametrize(
    "first, second",
    [
        ([SPEECH], [MUSIC]),
        ([SPEECH], None),
        ([SPEECH, MUSIC], [SPEECH]),
    ],
    ids=["speech-music", "speech-all", "two-one"],
)
def test_audioset_selections_by_category_are_named_apart(
    tmp_path, first, second
):
    """Two AudioSet selections differing only in their categories get
    two names, and a named selection carries a ``cat-`` part."""
    named = _dir_name(
        tmp_path, AudioSetDownloader, AudioSetSubsetConfig(categories=first)
    )
    other = _dir_name(
        tmp_path, AudioSetDownloader, AudioSetSubsetConfig(categories=second)
    )

    assert named != other
    assert any(part.startswith("cat-") for part in named.split("_")[1:])


def test_audioset_selections_by_fraction_are_named_apart(tmp_path):
    """Two AudioSet selections differing only in ``sample_fraction``
    get two names, each carrying a ``frac-`` part."""
    names = [
        _dir_name(
            tmp_path,
            AudioSetDownloader,
            AudioSetSubsetConfig(sample_fraction=fraction),
        )
        for fraction in (0.1, 0.2)
    ]

    assert names[0] != names[1]
    for name in names:
        assert any(part.startswith("frac-") for part in name.split("_")[1:])


@pytest.mark.parametrize(
    "subset_config, expected",
    [
        (AudioSetSubsetConfig(), "ds-audioset"),
        (AudioSetSubsetConfig(files_per_category=3), "ds-audioset_fpc-3"),
    ],
    ids=["default", "fpc"],
)
def test_audioset_names_without_categories_are_kept(
    tmp_path, subset_config, expected, readable_name
):
    """A selection naming no categories and no fraction keeps the
    readable parts of its name."""
    name = _dir_name(tmp_path, AudioSetDownloader, subset_config)

    assert readable_name(name) == expected


# 5. DigiFace-1M5 refuses to overwrite an existing set.


def _digiface5_on_disk(tmp_path):
    """A DigiFace-1M5 downloader whose dataset directory holds a file."""
    downloader = DigiFace1M5Downloader(
        config=_config(tmp_path, DigiFace1M5SubsetConfig(num_identities=10))
    )
    stimuli = downloader.get_dataset_dir() / "stimuli"
    stimuli.mkdir(parents=True)
    (stimuli / "0.png").write_bytes(b"image")
    return downloader


def test_digiface5_refuses_an_existing_set_before_a_fetch(tmp_path, fetches):
    """With ``force_download=False`` an existing set raises
    ``FileExistsError`` and no archive is fetched."""
    downloader = _digiface5_on_disk(tmp_path)

    with pytest.raises(FileExistsError):
        downloader.download(force_download=False)
    assert fetches == []


def test_digiface5_forced_download_proceeds_over_an_existing_set(
    tmp_path, fetches
):
    """With ``force_download=True`` the download goes on to fetch."""
    downloader = _digiface5_on_disk(tmp_path)

    with pytest.raises(_Stopped):
        downloader.download(force_download=True)
    assert fetches


# 6. Seeded category draws and the global random state.


@pytest.fixture
def unchanged_global_state():
    """Run a draw from a global state no seed-7 draw leaves behind.

    The global ``random`` state is set from a seed the draws do not
    use, so a draw that reseeds the global module cannot end on the
    state it started from. The state the test found is restored
    afterwards. Returns a function that runs ``draw``, asserts the
    global state is the same afterwards, and returns the result.
    """
    found = random.getstate()
    random.seed("test_strict_last_gaps")

    def run(draw):
        """Run ``draw`` and assert it left the global state alone."""
        before = random.getstate()
        result = draw()
        assert random.getstate() == before
        return result

    yield run
    random.setstate(found)


def test_imagenet_counted_draw_leaves_the_global_state(
    unchanged_global_state,
):
    """Seed 7 selects the five categories it selects today, and the
    global ``random`` state is untouched."""
    subset_config = ImageNet1KSubsetConfig(
        num_categories=5, category_selection_mode="random", random_seed=7
    )

    selected = unchanged_global_state(
        lambda: imagenet1k._counted_categories(subset_config)
    )

    assert selected == [154, 331, 404, 666, 970]


def test_food101_counted_draw_leaves_the_global_state(
    unchanged_global_state,
):
    """Seed 7 selects the five categories it selects today, and the
    global ``random`` state is untouched."""
    subset_config = Food101SubsetConfig(
        num_categories=5, category_selection_mode="random", random_seed=7
    )

    selected = unchanged_global_state(
        lambda: food101._counted_categories(subset_config)
    )

    assert selected == [6, 19, 41, 50, 83]


def _wordnet_candidates():
    """Twelve classes on three branches below one node."""
    return [(i, ["root", f"b{i % 3}", f"leaf{i}"], 0) for i in range(12)]


def test_imagenet_wordnet_draw_leaves_the_global_state(
    unchanged_global_state,
):
    """A seeded draw below a WordNet node selects what it selects
    today, and the global ``random`` state is untouched."""
    selected = unchanged_global_state(
        lambda: imagenet1k._draw_at_random(_wordnet_candidates(), 4, 7)
    )

    assert selected == [5, 2, 6, 0]


def test_imagenet_branch_draw_leaves_the_global_state(
    unchanged_global_state,
):
    """A seeded draw across branches selects what it selects today,
    and the global ``random`` state is untouched."""
    selected = unchanged_global_state(
        lambda: imagenet1k._draw_across_branches(_wordnet_candidates(), 4, 7)
    )

    assert selected == [4, 10, 0, 2]


# 7. The Hugging Face token on the command line.


def test_auth_token_reaches_imagenet1k_and_is_not_printed(
    captured, tmp_path, capsys
):
    """``--auth-token`` arrives as ``DownloadConfig.auth_token``, and
    the token appears in nothing the command prints."""
    config = _captured_config(
        captured, tmp_path, ["imagenet1k", "--auth-token", TOKEN]
    )

    assert config.auth_token == TOKEN
    printed = capsys.readouterr()
    assert TOKEN not in printed.out
    assert TOKEN not in printed.err


@pytest.mark.parametrize(
    "dataset", ["esc50", "food101", "things", "digiface1m5"]
)
def test_auth_token_is_refused_where_it_is_not_read(
    captured, tmp_path, dataset
):
    """A dataset that does not read ``auth_token`` refuses the flag,
    naming it, without repeating the token."""
    with pytest.raises(ValueError, match="--auth-token") as raised:
        _captured_config(captured, tmp_path, [dataset, "--auth-token", TOKEN])
    assert TOKEN not in str(raised.value)


# 8. ESC-50 declares its folds.


@pytest.mark.parametrize(
    "subset_config, expected",
    [
        (None, "ds-esc50"),
        (Esc50SubsetConfig(folds=[1, 3]), "ds-esc50_fold-13"),
        (
            Esc50SubsetConfig(categories=["dog", "rooster"]),
            "ds-esc50_cat-dog+rooster",
        ),
        (
            Esc50SubsetConfig(num_categories=3, files_per_category=4),
            "ds-esc50_cat-3_fpc-4",
        ),
    ],
    ids=["default", "folds", "categories", "counts"],
)
def test_esc50_names_are_kept(
    tmp_path, subset_config, expected, readable_name
):
    """ESC-50 directory names keep their readable parts."""
    name = _dir_name(tmp_path, Esc50Downloader, subset_config)

    assert readable_name(name) == expected


def test_esc50_declares_its_five_folds(tmp_path):
    """The catalogue entry names the five folds as published splits."""
    info = Esc50Downloader(config=_config(tmp_path)).info

    assert info.has_predefined_splits is True
    assert info.available_splits == ESC50_FOLDS


def test_esc50_records_its_five_folds(tmp_path):
    """The split names recorded for a set are the five folds."""
    downloader = Esc50Downloader(config=_config(tmp_path))

    assert downloader.source_splits == tuple(ESC50_FOLDS)


# 10. DigiFace names carry the splits they cut.


@pytest.mark.parametrize(
    "downloader_class, config_class",
    [
        (DigiFace1M5Downloader, DigiFace1M5SubsetConfig),
        (DigiFace1M72Downloader, DigiFace1M72SubsetConfig),
    ],
    ids=["1m5", "1m72"],
)
def test_a_digiface_directory_names_the_splits_it_cuts(
    tmp_path, downloader_class, config_class
):
    """A set cut into train and test carries ``split-train+test``."""
    subset_config = config_class(
        num_identities=10, splits=["train", "test"], split_ratios=RATIOS
    )

    name = _dir_name(tmp_path, downloader_class, subset_config)

    assert "split-train+test" in name.split("_")


_KEPT_NAMES = [
    (AudioSetDownloader, AudioSetSubsetConfig(), "ds-audioset"),
    (Fsd50kDownloader, Fsd50kSubsetConfig(), "ds-fsd50k"),
    (
        Fsd50kDownloader,
        Fsd50kSubsetConfig(splits=["eval"]),
        "ds-fsd50k_split-eval",
    ),
    (VggsoundDownloader, VggsoundSubsetConfig(), "ds-vggsound"),
    (
        VggsoundDownloader,
        VggsoundSubsetConfig(splits=["test"]),
        "ds-vggsound_split-test",
    ),
    (EcosetDownloader, EcosetSubsetConfig(), "ds-ecoset"),
    (NaturalSounds165Downloader, None, "ds-natural-sounds-165"),
    (
        NaturalSounds165Downloader,
        NaturalSounds165SubsetConfig(
            supercategories=["Music"], files_per_supercategory=2
        ),
        "ds-natural-sounds-165_super-1_fps-2",
    ),
    (
        Food101Downloader,
        Food101SubsetConfig(splits=["train"], num_categories=5),
        "ds-food101_split-train_cat-5_seed-42",
    ),
    (
        ImageNet1KDownloader,
        ImageNet1KSubsetConfig(
            splits=["train", "validation"], num_categories=5
        ),
        "ds-imagenet1k_split-train+validation_cat-5_stream",
    ),
    (ThingsDownloader, None, "ds-things"),
    (Hmdb51Downloader, None, "ds-hmdb51"),
    (DigiFace1M5Downloader, None, "ds-digiface1m5"),
    (
        DigiFace1M5Downloader,
        DigiFace1M5SubsetConfig(num_identities=10),
        "ds-digiface1m5_ids-10_seed-42",
    ),
    (
        DigiFace1M72Downloader,
        DigiFace1M72SubsetConfig(num_identities=10),
        "ds-digiface1m72_subset-1_ids-10_seed-42",
    ),
]


@pytest.mark.parametrize(
    "downloader_class, subset_config, expected",
    _KEPT_NAMES,
    ids=[expected for _, _, expected in _KEPT_NAMES],
)
def test_names_without_cut_or_joined_splits_are_kept(
    tmp_path, downloader_class, subset_config, expected, readable_name
):
    """A name holding no cut splits and at most one split word keeps
    its readable parts, followed by the seed where one is set."""
    name = _dir_name(tmp_path, downloader_class, subset_config)

    assert readable_name(name) == expected


# 11. Split words joined with "+" in request order.


@pytest.mark.parametrize(
    "downloader_class, subset_config, expected",
    [
        (
            EcosetDownloader,
            EcosetSubsetConfig(splits=["test", "train"]),
            "ds-ecoset_split-test+train",
        ),
        (
            Fsd50kDownloader,
            Fsd50kSubsetConfig(splits=["eval", "dev"]),
            "ds-fsd50k_split-eval+dev",
        ),
        (
            VggsoundDownloader,
            VggsoundSubsetConfig(splits=["test", "train"]),
            "ds-vggsound_split-test+train",
        ),
        (
            AudioSetDownloader,
            AudioSetSubsetConfig(splits=["eval", "balanced_train"]),
            "ds-audioset_split-eval+balancedtrain",
        ),
    ],
    ids=["ecoset", "fsd50k", "vggsound", "audioset"],
)
def test_split_words_are_joined_in_request_order(
    tmp_path, downloader_class, subset_config, expected, readable_name
):
    """Several splits are written as ``split_entity`` writes them."""
    name = _dir_name(tmp_path, downloader_class, subset_config)

    assert readable_name(name) == expected


# 12. The ImageNet-1K revision is resolved with the configured token.


def test_the_imagenet_revision_is_resolved_with_the_configured_token(
    monkeypatch, tmp_path
):
    """With only ``DownloadConfig(auth_token=...)`` set, the token
    reaches the Hub request that resolves the revision."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    asked = []

    class _Api:
        """A Hub client recording what each request carries."""

        def dataset_info(self, repo_id, **kwargs):
            """Record the request and report a head commit."""
            asked.append(("info", repo_id, kwargs))
            return SimpleNamespace(sha="c0ffee")

    def client(*args, **kwargs):
        """Record how the client was made and return it."""
        asked.append(("client", args, kwargs))
        return _Api()

    monkeypatch.setattr(sources, "_api", client)
    downloader = ImageNet1KDownloader(
        config=_config(tmp_path, auth_token=TOKEN)
    )

    assert downloader.source_revision == "c0ffee"
    assert TOKEN in repr(asked)


# 13. --random-seed for Natural-Sounds-165.


@pytest.mark.parametrize("seed", ["42", "7"])
def test_any_given_random_seed_is_refused_for_ns165(captured, tmp_path, seed):
    """Natural-Sounds-165 draws nothing at random, so an explicitly
    given ``--random-seed`` raises, whatever its value."""
    with pytest.raises(ValueError, match="--random-seed"):
        _captured_config(
            captured,
            tmp_path,
            ["natural-sounds-165", "--random-seed", seed],
        )


def test_ns165_without_a_seed_receives_none(captured, tmp_path):
    """Without ``--random-seed`` Natural-Sounds-165 receives no seed."""
    config = _captured_config(captured, tmp_path, ["natural-sounds-165"])

    assert getattr(config.subset_config, "random_seed", None) is None


@pytest.mark.parametrize("seed", ["42", "7"])
def test_any_given_random_seed_is_refused_for_digiface1m5(
    captured, tmp_path, seed
):
    """The command takes DigiFace-1M5 identities in order, so an
    explicitly given ``--random-seed`` raises, whatever its value."""
    with pytest.raises(ValueError, match="--random-seed"):
        _captured_config(
            captured, tmp_path, ["digiface1m5", "--random-seed", seed]
        )


def test_digiface1m5_without_a_seed_receives_none(captured, tmp_path):
    """Without ``--random-seed`` DigiFace-1M5 receives no seed, so its
    record names no seed it did not use."""
    config = _captured_config(captured, tmp_path, ["digiface1m5"])

    assert getattr(config.subset_config, "random_seed", None) is None


@pytest.mark.parametrize(
    "dataset",
    [
        "digiface1m72",
        "imagenet1k",
        "food101",
        "esc50",
        "fsd50k",
        "vggsound",
        "audioset",
        "ecoset",
        "things",
        "hmdb51",
        "ucf101",
    ],
)
def test_the_default_seed_stays_42_where_a_seed_is_read(
    captured, tmp_path, dataset
):
    """Without ``--random-seed`` a dataset that reads the seed
    receives 42."""
    config = _captured_config(captured, tmp_path, [dataset])

    assert config.subset_config.random_seed == 42


# 15. The DigiFace-1M72 configuration helper's default subsets.


def _helper_archives(tmp_path, n_ids):
    """The archive names chosen for the helper's configuration of
    ``n_ids`` identities, naming no subsets."""
    config = get_digiface1m72_config(n_ids=n_ids)
    config.data_dir = str(tmp_path / "data")
    config.cache_dir = str(tmp_path / "cache")
    config.verbose = False
    urls = DigiFace1M72Downloader(config=config).get_download_urls()
    return [url.rsplit("/", 1)[-1] for url in urls]


def test_the_digiface72_helper_names_no_subsets_by_default():
    """Without ``subsets`` the configuration names no subsets."""
    config = get_digiface1m72_config()

    assert config.subset_config.digiface72_subsets is None


def test_a_small_count_from_the_digiface72_helper_fetches_one_archive(
    tmp_path,
):
    """Ten identities without ``subsets`` come from one archive."""
    assert len(_helper_archives(tmp_path, 10)) == 1


def test_a_large_count_from_the_digiface72_helper_fetches_the_fewest(
    tmp_path,
):
    """3,000 identities without ``subsets`` are accepted and come from
    the two archives that hold them, not all five."""
    assert len(_helper_archives(tmp_path, 3000)) == 2
