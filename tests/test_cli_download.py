"""Tests for the dnndatasets CLI download command.

``cmd_download`` maps the generic command-line flags onto a
dataset-specific subset config before handing it to the downloader.
Each dataset reads a different set of flags, so a dataset that is
registered but has no branch of its own falls through to the generic
path and silently loses its options. That mapping is pinned here.

The downloader is replaced throughout: the fixture reports the dataset
as already present, which returns from ``cmd_download`` before it can
reach the network. ``--force`` goes past that check, so the fake also
answers ``download()`` with the result shape the command reads.
"""

import pytest

from dnndatasets.audition.fsd50k import Fsd50kSubsetConfig
from dnndatasets.audition.vggsound import VggsoundSubsetConfig


@pytest.fixture
def captured_config(monkeypatch, tmp_path):
    """Neutralise the downloader and capture the config it is given.

    Both the dataset-specific class and the registry factory are
    replaced, so no code path can start a real download regardless of
    which branch ``cmd_download`` takes.
    """
    import dnndatasets.api as api

    captured = {}

    class _FakeDownloader:
        """Downloader stand-in that records its config and reports the dataset
        as present."""

        def __init__(self, config=None):
            """Record the config the command passes."""
            captured["config"] = config

        def get_dataset_dir(self):
            """Return a directory under the test's temporary path."""
            return tmp_path / "ds-fsd50k"

        def is_downloaded(self):
            """Report the dataset as already downloaded."""
            return True

        def is_complete(self):
            """Report the dataset on disk as complete."""
            return True

        def download(self):
            """Reached only when --force overrides the check above.

            Returning the result shape keeps the fixture's promise that
            no path can start a real download.
            """
            captured["downloaded"] = True
            return {"dataset_dir": tmp_path / "ds-fsd50k"}

    def _fake_factory(name, config=None):
        """Return the stand-in downloader for any registered name."""
        return _FakeDownloader(config=config)

    for name in (
        "Fsd50kDownloader",
        "VggsoundDownloader",
        "Food101Downloader",
    ):
        monkeypatch.setattr(api, name, _FakeDownloader, raising=False)
    monkeypatch.setattr(api, "create_dataset_downloader", _fake_factory)
    return captured


def _subset_for(captured_config, arguments):
    """Run the download command on ``arguments`` and return the subset
    configuration the downloader was given."""
    from dnndatasets.cli.main import cmd_download, create_parser

    args = create_parser().parse_args(["download", *arguments])

    assert cmd_download(args) == 0
    return captured_config["config"].subset_config


@pytest.mark.parametrize(
    "name, config_class, split, defaults",
    [
        pytest.param(
            "fsd50k",
            Fsd50kSubsetConfig,
            "dev",
            ["dev", "eval"],
            id="fsd50k",
        ),
        pytest.param(
            "vggsound",
            VggsoundSubsetConfig,
            "test",
            ["train", "test"],
            id="vggsound",
        ),
    ],
)
def test_download_builds_the_audio_subset_config(
    captured_config, name, config_class, split, defaults
):
    """The FSD50K and VGGSound flags arrive in the dataset's own subset
    config, which the command builds itself, and without --splits the
    dataset requests both of its official splits."""
    subset = _subset_for(
        captured_config,
        [
            name,
            "--splits",
            split,
            "--n-categories",
            "10",
            "--n-per-category",
            "5",
            "--random-seed",
            "7",
        ],
    )

    assert isinstance(subset, config_class)
    assert subset.splits == [split]
    assert subset.num_categories == 10
    assert subset.files_per_category == 5
    assert subset.random_seed == 7
    assert _subset_for(captured_config, [name]).splits == defaults


def test_download_rejects_a_split_the_dataset_does_not_publish(
    captured_config,
):
    """A split the dataset does not publish raises.

    The subset config raises on an unknown split, and the command lets
    that through; turning it into a message and a status is the entry
    point's job, which tests/test_strict_no_catching.py covers.
    """
    from dnndatasets.cli.main import cmd_download, create_parser

    args = create_parser().parse_args(
        ["download", "fsd50k", "--splits", "train"]
    )

    with pytest.raises(ValueError, match="dev"):
        cmd_download(args)


def test_download_builds_the_imagenet_subset_config(
    captured_config, monkeypatch
):
    """The ImageNet-1K flags arrive in an ImageNet-1K subset config."""
    import dnndatasets.api as api
    from dnndatasets.cli.main import cmd_download, create_parser

    class _FakeDownloader:
        """Downloader stand-in that records its config and reports the dataset
        as present."""

        def __init__(self, config=None):
            """Record the config the command passes."""
            captured_config["config"] = config

        def get_dataset_dir(self):
            """Return no directory."""
            return None

        def is_downloaded(self):
            """Report the dataset as already downloaded."""
            return True

        def is_complete(self):
            """Report the dataset on disk as complete."""
            return True

    monkeypatch.setattr(
        api, "ImageNet1KDownloader", _FakeDownloader, raising=False
    )

    args = create_parser().parse_args(
        [
            "download",
            "imagenet1k",
            "--categories",
            "n01440764,n01443537",
            "--n-per-category",
            "2",
        ]
    )
    cmd_download(args)

    subset = captured_config["config"].subset_config
    assert subset.categories == ["n01440764", "n01443537"]
    assert subset.files_per_category == 2


def test_download_food101_builds_a_config_its_factory_accepts(
    captured_config,
):
    """A Food-101 download builds a config ``get_food101_config`` accepts.

    ``get_food101_config`` declares ``splits``, and an unknown keyword
    falls through its ``**kwargs`` into ``DownloadConfig`` and raises.
    Every invocation builds this config, because ``split_list`` falls
    back to ``["train"]`` when ``--splits`` is absent, and every split
    named in ``--splits`` reaches it.
    """
    plain = _subset_for(
        captured_config, ["food101", "--categories", "pizza,sushi"]
    )
    both = _subset_for(captured_config, ["food101", "--splits", "train,test"])

    assert plain.categories == ["pizza", "sushi"]
    assert plain.splits == ["train"]
    assert both.splits == ["train", "test"]


def test_download_food101_still_applies_the_general_flags(captured_config):
    """The branch rebuilds the config, so these have to be re-applied."""
    from dnndatasets.cli.main import cmd_download, create_parser

    args = create_parser().parse_args(
        [
            "download",
            "food101",
            "--categories",
            "pizza",
            "-o",
            "/tmp/somewhere",
            "--no-progress",
            "--force",
            "--cache-dir",
            "/tmp/cache",
        ]
    )

    assert cmd_download(args) == 0

    config = captured_config["config"]
    assert str(config.data_dir) == "/tmp/somewhere"
    assert config.show_progress is False
    assert config.force_download is True
    assert str(config.cache_dir) == "/tmp/cache"


def _download_args(arguments):
    """Parse ``arguments`` as a ``download`` command line."""
    from dnndatasets.cli.main import create_parser

    return create_parser().parse_args(["download", *arguments])


def test_download_reads_the_ecoset_password_from_a_file(
    captured_config, tmp_path
):
    """--password-file hands the file's content to ecoset as password,
    without the line break that ends the file."""
    from dnndatasets.cli.main import cmd_download

    password_file = tmp_path / "ecoset_password"
    password_file.write_text("open sesame\n")

    args = _download_args(["ecoset", "--password-file", str(password_file)])

    assert cmd_download(args) == 0
    assert captured_config["config"].password == "open sesame"


def test_download_without_password_file_passes_no_password(captured_config):
    """Without --password-file ecoset is configured without a password."""
    from dnndatasets.cli.main import cmd_download

    assert cmd_download(_download_args(["ecoset"])) == 0
    assert captured_config["config"].password is None


def test_download_refuses_password_file_for_other_datasets(
    captured_config, tmp_path
):
    """Only ecoset reads --password-file."""
    from dnndatasets.cli.main import cmd_download

    password_file = tmp_path / "password"
    password_file.write_text("open sesame\n")

    args = _download_args(["things", "--password-file", str(password_file)])

    with pytest.raises(ValueError, match="--password-file"):
        cmd_download(args)


def test_download_missing_password_file_raises(captured_config, tmp_path):
    """A password file that does not exist raises."""
    from dnndatasets.cli.main import cmd_download

    missing = tmp_path / "missing"
    args = _download_args(["ecoset", "--password-file", str(missing)])

    with pytest.raises(FileNotFoundError):
        cmd_download(args)


def test_download_empty_password_file_raises(captured_config, tmp_path):
    """A password file without a password is refused."""
    from dnndatasets.cli.main import cmd_download

    password_file = tmp_path / "password"
    password_file.write_text("\n")
    args = _download_args(["ecoset", "--password-file", str(password_file)])

    with pytest.raises(ValueError, match="empty"):
        cmd_download(args)
