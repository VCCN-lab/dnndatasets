"""Tests for placing a stimulus set under DataLad version control.

Placing the output under version control pins what was written: the
layout, events files and description go into git, where they can be
read from the history, and the stimulus files go into git-annex, which
keeps their checksums without storing them twice.

DataLad is optional. It is imported when asked for, and its absence is
reported.
"""

import shutil
import stat
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from dnndatasets.version_control import (
    GITATTRIBUTES,
    place_under_version_control,
)


@pytest.fixture
def datalad(monkeypatch):
    """Stand in for datalad.api, recording what it is asked to do."""
    calls = []

    api = SimpleNamespace(
        create=lambda **kwargs: calls.append(("create", kwargs)),
        save=lambda **kwargs: calls.append(("save", kwargs)),
    )
    monkeypatch.setitem(sys.modules, "datalad", SimpleNamespace(api=api))
    monkeypatch.setitem(sys.modules, "datalad.api", api)
    return calls


@pytest.fixture
def private_root():
    """A directory outside every root the refusal names.

    pytest's ``tmp_path`` lives under the system temporary directory,
    which is one of those roots, so a test that needs a path the
    refusal accepts cannot use it. git-annex leaves its objects and
    their directories read-only, so everything is made writable before
    the directory is removed.
    """
    root = Path(tempfile.mkdtemp(prefix="dnndatasets-vc-", dir=Path.home()))
    yield root
    for path in [root, *root.rglob("*")]:
        if not path.is_symlink():
            path.chmod(path.stat().st_mode | stat.S_IWUSR)
    shutil.rmtree(root)


def test_the_output_directory_becomes_a_dataset(private_root, datalad):
    """The directory is what datalad is asked to create, and the whole
    directory is saved with the configuration in the commit message.
    The written .gitattributes sends metadata to git and stimuli to
    git-annex, and DataLad's per-file result rendering, one line per
    file added, is disabled.

    Asserted argument by argument, so an added keyword does not break
    it.
    """
    place_under_version_control(
        private_root, configuration={"num_categories": 37, "random_seed": 42}
    )

    created = dict(datalad)["create"]
    saved = dict(datalad)["save"]
    assert created["path"] == str(private_root)
    assert created["force"] is True
    assert saved["dataset"] == str(private_root)
    assert saved["path"] == str(private_root)
    assert "num_categories" in saved["message"]
    assert "37" in saved["message"]
    assert created["result_renderer"] == "disabled"
    assert saved["result_renderer"] == "disabled"
    written = (private_root / ".gitattributes").read_text()
    assert written == GITATTRIBUTES
    assert "* annex.largefiles=nothing" in written
    assert "stimuli/** annex.largefiles=anything" in written


def test_a_missing_datalad_is_reported(private_root, monkeypatch):
    """Asking for version control without DataLad installed raises."""
    monkeypatch.setitem(sys.modules, "datalad", None)
    monkeypatch.setitem(sys.modules, "datalad.api", None)

    with pytest.raises(ImportError, match="datalad"):
        place_under_version_control(private_root)


def test_nothing_is_versioned_when_the_flag_is_off(tmp_path, monkeypatch):
    """A download with version control off does not place the set under it."""
    from dnndatasets.base import DownloadConfig
    from dnndatasets.vision.imagenet1k import ImageNet1KDownloader

    called = []
    monkeypatch.setattr(
        "dnndatasets.base.place_under_version_control",
        lambda *args, **kwargs: called.append(args),
    )
    downloader = ImageNet1KDownloader(config=DownloadConfig(data_dir=tmp_path))

    downloader.apply_version_control(tmp_path)

    assert called == []


def test_the_output_is_versioned_with_its_configuration(tmp_path, monkeypatch):
    """A download with version control on places the set under it with its
    configuration."""
    from dnndatasets.base import DownloadConfig
    from dnndatasets.vision.imagenet1k import (
        ImageNet1KDownloader,
        ImageNet1KSubsetConfig,
    )

    recorded = {}
    monkeypatch.setattr(
        "dnndatasets.base.place_under_version_control",
        lambda path, configuration=None: recorded.update(
            path=path, configuration=configuration
        ),
    )
    config = DownloadConfig(
        data_dir=tmp_path,
        subset_config=ImageNet1KSubsetConfig(num_categories=7),
        version_control=True,
    )

    ImageNet1KDownloader(config=config).apply_version_control(tmp_path)

    assert recorded["path"] == tmp_path
    assert recorded["configuration"]["num_categories"] == 7


@pytest.mark.parametrize("parent", ["/tmp/{name}"])
def test_a_set_under_a_shared_directory_is_refused(parent, tmp_path, datalad):
    """A set under a directory shared between accounts is refused.

    DataLad walks up from the dataset's parent looking for an
    enclosing repository, and initialises what it finds, so a ``.git``
    directory in a shared ``/tmp`` would make that directory a dataset
    root for every account on the machine. ``/tmp``'s sticky bit does
    not prevent creating ``/tmp/.git``. A set below a shared root, at
    any depth, is refused, the refusal names the directory, and
    nothing reaches DataLad.
    """
    shared = Path(parent.format(name=tmp_path.name)) / "ds-food101_cat-3"

    with pytest.raises(ValueError, match="shared"):
        place_under_version_control(shared)

    assert datalad == [], "nothing may reach datalad"


def test_a_set_under_the_callers_own_directory_is_accepted(
    private_root, datalad
):
    """The refusal is about directories shared with other accounts,
    not about temporary ones: a run that makes its own directory under
    a private root is what the examples do. A private directory named
    ``tmp``, ``scratch`` or ``var`` is the caller's own, so the refusal
    matches on the shared root and not on the name."""
    for name in ("", "tmp", "scratch", "var"):
        dataset_dir = private_root / name / "ds-food101_cat-3"
        dataset_dir.mkdir(parents=True)

        result = place_under_version_control(dataset_dir)

        assert result["dataset_dir"] == str(dataset_dir)


@pytest.mark.skipif(
    shutil.which("git-annex") is None, reason="git-annex is not installed"
)
def test_a_versioned_set_verifies_against_its_manifest(private_root):
    """A set placed under version control after its manifest was
    written verifies clean: what DataLad adds (its repository and the
    attributes file) is not part of the set the manifest describes,
    and a file of the set changed afterwards is still reported."""
    pytest.importorskip("datalad.api")
    from dnndatasets.checksums import verify_manifest, write_manifest

    dataset_dir = private_root / "ds-stub"
    (dataset_dir / "stimuli").mkdir(parents=True)
    (dataset_dir / "stimuli" / "a.jpg").write_bytes(b"stimulus")
    (dataset_dir / "dataset_description.json").write_text('{"Name": "stub"}')
    write_manifest(dataset_dir)

    place_under_version_control(dataset_dir, configuration={"seed": 42})

    assert (dataset_dir / ".git").is_dir()
    assert verify_manifest(dataset_dir) == {}

    (dataset_dir / "dataset_description.json").write_text('{"Name": "x"}')

    assert verify_manifest(dataset_dir) == {
        "dataset_description.json": "changed"
    }
