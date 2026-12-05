"""Tests for download atomicity, verification, and error attribution.

Downloads land in a cache that later runs resume from, and the resume
check is the presence of a file at the target path. Three properties
have to hold for that check to mean what it claims, and each is pinned
here.

Atomicity
    An interrupted transfer raises and must leave nothing at the
    target path, so a resumed run re-fetches the file. The FSD50K
    audio parts are several GB each, which is exactly where an
    interrupted transfer is most likely and least visible.

Verification
    ``DownloadConfig.verify_integrity`` defaults to True. While it is
    set, a payload whose checksum does not match the published one is
    rejected with an error and never cached.

Attribution
    A local failure (no write permission, a full disk) surfaces as
    itself, not as a transfer failure blamed on the remote server.
"""

import builtins
import hashlib
import re
import zipfile

import pytest

from dnndatasets import utils

_PAYLOAD = b"fsd50k-ground-truth-archive-bytes" * 64
_URL = "https://zenodo.org/records/4060432/files/archive.zip"


def _md5(data):
    """Return the MD5 hex digest of ``data``."""
    return hashlib.md5(data).hexdigest()


class _FakeResponse:
    """Stand-in for a streamed ``requests`` response.

    ``declared_length`` overrides the advertised content-length so a
    short delivery can be distinguished from a complete one.
    ``fail_after`` raises once that many bytes have been yielded, and
    caps the chunk size so the cut-off is reached whatever chunk size
    the caller asked for. ``encoding`` is advertised as the
    content-encoding.
    """

    def __init__(
        self, body, declared_length=None, fail_after=None, encoding=None
    ):
        """Keep the body and advertise its length as content-length."""
        self._body = body
        self._fail_after = fail_after
        length = len(body) if declared_length is None else declared_length
        self.headers = {"content-length": str(length)}
        if encoding is not None:
            self.headers["content-encoding"] = encoding

    def raise_for_status(self):
        """Report a successful status."""
        return None

    def iter_content(self, chunk_size=1):
        """Yield the body in chunks, failing after ``fail_after`` bytes."""
        sent = 0
        if self._fail_after is not None:
            chunk_size = min(chunk_size, self._fail_after)
        while sent < len(self._body):
            if self._fail_after is not None and sent >= self._fail_after:
                raise ConnectionError("connection reset mid-transfer")
            end = sent + chunk_size
            chunk = self._body[sent:end]
            sent += len(chunk)
            yield chunk


class _FakeRequests:
    """Records the URLs asked for and hands back scripted responses.

    It stands in for both the ``requests`` module and the session
    ``Session`` returns, so a download gets the scripted responses
    whichever it calls ``get`` on.
    """

    def __init__(self, response_factory):
        """Keep the response factory and start an empty call log."""
        self._factory = response_factory
        self.calls = []

    def Session(self):
        """Return this stub as the session."""
        return self

    def mount(self, prefix, adapter):
        """Accept a transport adapter and ignore it."""

    def __enter__(self):
        """Enter the session context."""
        return self

    def __exit__(self, *exc_info):
        """Leave the session context; exceptions pass through."""

    def get(self, url, headers=None, stream=False, timeout=None):
        """Record the URL and return a scripted response."""
        self.calls.append(url)
        return self._factory()


@pytest.fixture
def fake_requests(monkeypatch):
    """Install a scripted transport in place of ``requests``."""

    def install(response_factory):
        """Replace ``requests`` with a stub serving the given responses."""
        stub = _FakeRequests(response_factory)
        monkeypatch.setattr(utils, "requests", stub)
        return stub

    return install


@pytest.fixture
def cache_dir(tmp_path):
    """A download cache directory that starts out empty."""
    path = tmp_path / "cache"
    path.mkdir()
    return path


def _download(target, **kwargs):
    """Download ``_URL`` to ``target`` with one attempt."""
    kwargs.setdefault("max_retries", 1)
    kwargs.setdefault("show_progress", False)
    return utils.download_file_with_progress(
        url=_URL, filepath=target, **kwargs
    )


def test_an_interrupted_transfer_leaves_no_partial_artifacts(
    cache_dir, fake_requests
):
    """A transfer cut off mid-way raises and leaves the cache directory
    empty."""
    fake_requests(lambda: _FakeResponse(_PAYLOAD, fail_after=64))

    with pytest.raises(ConnectionError):
        _download(cache_dir / "FSD50K.dev_audio.z01")

    assert list(cache_dir.iterdir()) == []


def test_an_interrupted_transfer_does_not_clobber_an_existing_file(
    cache_dir, fake_requests
):
    """A transfer cut off mid-way raises and keeps an existing file
    intact."""
    fake_requests(lambda: _FakeResponse(_PAYLOAD, fail_after=64))
    target = cache_dir / "FSD50K.dev_audio.z01"
    target.write_bytes(b"a complete earlier copy")

    with pytest.raises(ConnectionError):
        _download(target)

    assert target.read_bytes() == b"a complete earlier copy"


def test_a_short_payload_is_rejected_against_content_length(
    cache_dir, fake_requests
):
    """A body shorter than its content-length is rejected: the download
    warns with the sizes, raises naming the file, and writes nothing."""
    truncated = _PAYLOAD[:100]
    fake_requests(
        lambda: _FakeResponse(truncated, declared_length=len(_PAYLOAD))
    )
    target = cache_dir / "FSD50K.dev_audio.z01"

    with pytest.warns(UserWarning, match="Incomplete download"):
        with pytest.raises(RuntimeError, match=target.name):
            _download(target)
    assert list(cache_dir.iterdir()) == []


def test_a_checksum_mismatch_rejects_the_payload(cache_dir, fake_requests):
    """A payload whose checksum differs is rejected: the download warns,
    raises naming the file, and writes nothing."""
    fake_requests(lambda: _FakeResponse(_PAYLOAD))
    target = cache_dir / "FSD50K.ground_truth.zip"

    with pytest.warns(UserWarning, match="Checksum mismatch"):
        with pytest.raises(RuntimeError, match=target.name):
            _download(target, expected_hash=_md5(b"different bytes"))
    assert list(cache_dir.iterdir()) == []


def test_a_matching_checksum_accepts_the_payload(cache_dir, fake_requests):
    """A complete transfer writes every byte of the payload, with or
    without a checksum to match, and a payload whose checksum matches
    is written."""
    fake_requests(lambda: _FakeResponse(_PAYLOAD))
    unchecked = cache_dir / "FSD50K.dev_audio.z01"
    checked = cache_dir / "FSD50K.ground_truth.zip"

    assert _download(unchecked) is True
    assert _download(checked, expected_hash=_md5(_PAYLOAD)) is True
    assert unchecked.read_bytes() == _PAYLOAD
    assert checked.read_bytes() == _PAYLOAD


def test_a_local_write_failure_propagates(
    cache_dir, fake_requests, monkeypatch
):
    """A permission error while writing locally is raised as itself."""
    fake_requests(lambda: _FakeResponse(_PAYLOAD))
    real_open = builtins.open

    def guarded_open(file, mode="r", *args, **kwargs):
        """Refuse writes into the cache directory with PermissionError."""
        writing = any(flag in mode for flag in ("w", "a", "x"))
        if writing and str(file).startswith(str(cache_dir)):
            raise PermissionError(f"read-only cache: {file}")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)

    with pytest.raises(PermissionError):
        _download(cache_dir / "FSD50K.dev_audio.z01")


def _write_ground_truth_zip(path):
    """Write a minimal FSD50K ground-truth archive to ``path``."""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "FSD50K.ground_truth/vocabulary.csv", "0,Accordion,/m/0mkg\n"
        )
        archive.writestr(
            "FSD50K.ground_truth/dev.csv", "fname,labels,mids,split\n"
        )
        archive.writestr("FSD50K.ground_truth/eval.csv", "fname,labels,mids\n")


def test_fsd50k_publishes_a_checksum_for_every_file_it_downloads():
    """Every FSD50K file fetched has a published MD5 checksum."""
    from dnndatasets.audition import fsd50k

    expected = {"FSD50K.ground_truth.zip"}
    for parts in fsd50k.FSD50K_AUDIO_PARTS.values():
        expected.update(parts)

    assert set(fsd50k.FSD50K_CHECKSUMS) == expected
    for name, digest in fsd50k.FSD50K_CHECKSUMS.items():
        assert re.fullmatch(r"[0-9a-f]{32}", digest), name


def _capture_ground_truth_download(monkeypatch, cache_dir, verify):
    """Return the arguments FSD50K passes when fetching its ground truth."""
    from dnndatasets.audition import fsd50k
    from dnndatasets.base import DownloadConfig

    captured = {}

    def fake_download(**kwargs):
        """Record the arguments and write a ground-truth archive."""
        captured.update(kwargs)
        _write_ground_truth_zip(kwargs["filepath"])
        return True

    monkeypatch.setattr(fsd50k, "download_file_with_progress", fake_download)
    config = DownloadConfig(verify_integrity=verify)
    fsd50k._ensure_ground_truth(cache_dir, config)
    return captured


def test_ground_truth_download_passes_its_published_checksum(
    cache_dir, monkeypatch
):
    """The ground-truth download is checked against its published MD5."""
    from dnndatasets.audition import fsd50k

    captured = _capture_ground_truth_download(
        monkeypatch, cache_dir, verify=True
    )

    assert (
        captured["expected_hash"]
        == fsd50k.FSD50K_CHECKSUMS["FSD50K.ground_truth.zip"]
    )


def test_verify_integrity_false_skips_the_checksum(cache_dir, monkeypatch):
    """With verification off, no checksum is passed to the download."""
    captured = _capture_ground_truth_download(
        monkeypatch, cache_dir, verify=False
    )

    assert captured["expected_hash"] is None


def test_a_gzip_encoded_response_is_not_rejected_as_short(
    cache_dir, fake_requests
):
    """Content-Length describes the compressed body, not the file.

    Servers that apply transfer compression advertise the compressed
    size while the client decompresses transparently, so the bytes
    written exceed Content-Length. Comparing the two discards a
    complete file, and raw.githubusercontent.com serves text this way.
    """
    payload = b"stim28_big_band_music,Music\n" * 60
    fake_requests(
        lambda: _FakeResponse(
            payload, declared_length=len(payload) // 3, encoding="gzip"
        )
    )
    target = cache_dir / "labels.csv"

    assert _download(target) is True
    assert target.read_bytes() == payload
