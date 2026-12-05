"""Tests for writing one stimulus and reporting what was left out.

A set of fifty thousand images is not abandoned because one of them is
in a mode JPEG cannot hold, or is not an image at all. Such an entry
is reported as unwritable for the caller to count. An image whose data
is truncated raises.

The number of images left out goes into the result, and one warning
reports it at the end.
"""

import warnings

import pytest
from PIL import Image


def test_what_cannot_be_written_is_reported_not_raised(tmp_path):
    """An alpha channel cannot go into a JPEG, and something that is not
    an image cannot be written either. Each answers False, so the
    caller counts it and carries on, and one such image does not end
    the download."""
    from dnndatasets.utils import write_jpeg

    alpha = write_jpeg(Image.new("RGBA", (8, 8)), tmp_path / "alpha.jpg")
    text = write_jpeg("not an image", tmp_path / "text.jpg")

    assert alpha is False
    assert text is False


def test_the_quality_is_passed_through(tmp_path):
    """Food-101 writes at 95; ImageNet leaves the default."""
    from dnndatasets.utils import write_jpeg

    better = tmp_path / "better.jpg"
    default = tmp_path / "default.jpg"
    image = Image.effect_noise((64, 64), 32).convert("RGB")

    assert write_jpeg(image, better, quality=95) is True
    assert write_jpeg(image, default) is True
    assert better.stat().st_size > default.stat().st_size


def test_skipped_entries_are_warned_about_once():
    """Skipped entries produce one warning stating how many of the total."""
    from dnndatasets.utils import warn_about_skipped

    with pytest.warns(UserWarning, match="3 of 100"):
        warn_about_skipped(3, 100)


def test_nothing_is_said_when_nothing_was_skipped():
    """No warning is raised when nothing was skipped."""
    from dnndatasets.utils import warn_about_skipped

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_about_skipped(0, 100)


# extract_archive is exported from dnndatasets.api and contributing.rst
# recommends it as the way a downloader unpacks what it fetched.
# Path('x.tar.gz').suffix is '.gz', so a .tar.gz has to be recognised
# by its full suffix to be extracted as a tarball.


def _tarball(directory, name, mode):
    """Write a tar archive holding one member and return its path."""
    import tarfile

    (directory / "member.txt").write_text("hello")
    path = directory / name
    with tarfile.open(path, mode) as archive:
        archive.add(directory / "member.txt", arcname="member.txt")
    return path


def _zip(directory, name="bundle.zip"):
    """Write a zip archive holding one member and return its path."""
    import zipfile

    path = directory / name
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("member.txt", "hello")
    return path


def test_a_zip_is_extracted(tmp_path):
    """A zip archive is extracted."""
    from dnndatasets.utils import extract_archive

    out = tmp_path / "out"

    assert extract_archive(_zip(tmp_path), out) is True
    assert (out / "member.txt").read_text() == "hello"


@pytest.mark.parametrize("name", ["b.tar.gz"])
def test_a_tar_gz_is_extracted_rather_than_only_decompressed(tmp_path, name):
    """The member of a .tar.gz comes out, not a .tar sitting where it
    was put."""
    from dnndatasets.utils import extract_archive

    out = tmp_path / "out"

    assert extract_archive(_tarball(tmp_path, name, "w:gz"), out) is True
    assert (out / "member.txt").read_text() == "hello"
    assert not (out / "b.tar").exists()


def test_a_standalone_gz_is_decompressed(tmp_path):
    """A .gz that is not a tarball holds one file and yields one."""
    import gzip

    from dnndatasets.utils import extract_archive

    path = tmp_path / "notes.txt.gz"
    with gzip.open(path, "wb") as handle:
        handle.write(b"hello")
    out = tmp_path / "out"

    assert extract_archive(path, out) is True
    assert (out / "notes.txt").read_bytes() == b"hello"


def test_a_format_it_cannot_read_is_refused(tmp_path):
    """An archive format extract_archive cannot read raises; it is not
    reported as damaged."""
    from dnndatasets.utils import extract_archive

    path = tmp_path / "bundle.rar"
    path.write_bytes(b"Rar!")

    with pytest.raises(ValueError, match="rar"):
        extract_archive(path, tmp_path / "out")


def test_a_damaged_archive_is_left_where_it_is(tmp_path):
    """``remove_archive`` removes what was extracted, not what failed."""
    from dnndatasets.utils import extract_archive

    path = tmp_path / "bundle.zip"
    path.write_bytes(b"not a zip at all")

    with pytest.raises(RuntimeError):
        extract_archive(path, tmp_path / "out", remove_archive=True)

    assert path.is_file()
