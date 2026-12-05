"""Failures raise where they happen and reach the reader once.

A download that fails every attempt, a damaged archive, a corrupt
image, a dataset description that is not JSON and a wrong password for
an encrypted entry each raise. The error a reader sees is the one that
occurred, not a second error raised while handling it, and nothing
half-written is left behind. Transfers cut short and payloads that do
not match their checksum are covered in test_download_integrity.py.

The command line tool lets a failure leave ``main``. The console entry
point reports it as one line on standard error and leaves with status
1, and shows the traceback when the traceback variable is set.

Downloads are served by a local HTTP server, so the retries and the
status codes are those ``requests`` meets on the network.
"""

import io
import json
import re
import subprocess
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from shutil import which

import pytest
import requests
from PIL import Image

_PAYLOAD = b"archive-bytes-served-by-the-local-server" * 64
_PASSWORD = b"testpw"


def _ok(body):
    """Return a scripted response delivering ``body`` whole."""
    return 200, body, len(body)


def _unavailable():
    """Return a scripted 503 response with an empty body."""
    return 503, b"", 0


def _handler(script, hits):
    """Return a request handler answering GETs from ``script`` in turn.

    Each entry is ``(status, body, advertised_length)``. The last
    entry answers every request after the script runs out. The path of
    every request is appended to ``hits``.
    """

    class Handler(BaseHTTPRequestHandler):
        """Answer each GET with the next scripted response."""

        def do_GET(self):
            """Send the next scripted status, length and body."""
            status, body, length = script[min(len(hits), len(script) - 1)]
            hits.append(self.path)
            self.send_response(status)
            self.send_header("Content-Length", str(length))
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def log_message(self, *args):
            """Keep request logs out of the test output."""

    return Handler


@pytest.fixture
def serve():
    """Start local HTTP servers answering from scripted responses."""
    servers = []

    def start(*script):
        """Serve ``script``; return the archive URL and the request log."""
        hits = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(script, hits))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}/archive.zip", hits

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def cache_dir(tmp_path):
    """A download cache directory that starts out empty."""
    path = tmp_path / "cache"
    path.mkdir()
    return path


def _download(url, target, **kwargs):
    """Fetch ``url`` to ``target`` without a progress bar."""
    from dnndatasets.utils import download_file_with_progress

    return download_file_with_progress(
        url, target, show_progress=False, **kwargs
    )


def test_a_transient_server_error_is_retried(serve, cache_dir):
    """A 503 followed by the file is fetched again and the file
    written."""
    url, hits = serve(_unavailable(), _ok(_PAYLOAD))
    target = cache_dir / "archive.zip"

    assert _download(url, target, max_retries=3) is True
    assert target.read_bytes() == _PAYLOAD
    assert len(hits) == 2


def test_a_download_failing_every_attempt_raises_naming_the_url(
    serve, cache_dir
):
    """Each allowed attempt is made, then the last failure raises with
    the URL in its message, and the cache stays empty."""
    url, hits = serve(_unavailable())

    with pytest.raises(requests.HTTPError, match=re.escape(url)):
        _download(url, cache_dir / "archive.zip", max_retries=2)

    assert len(hits) == 2
    assert list(cache_dir.iterdir()) == []


@pytest.mark.parametrize("name", ["broken.zip", "broken.tar", "broken.gz"])
def test_a_damaged_archive_raises_before_anything_is_extracted(tmp_path, name):
    """An archive whose bytes are not of its kind raises with its name
    in the message before the output directory is created, and the
    error raised is the only one in the traceback."""
    from dnndatasets.utils import extract_archive

    archive = tmp_path / name
    archive.write_bytes(b"these bytes are not an archive of any kind")
    out = tmp_path / "out"

    with pytest.raises(RuntimeError, match=re.escape(name)) as excinfo:
        extract_archive(archive, out)

    assert not out.exists()
    assert excinfo.value.__context__ is None


@pytest.fixture
def truncated_jpeg():
    """A JPEG whose second half was never received."""
    buffer = io.BytesIO()
    Image.effect_noise((64, 64), 32).convert("RGB").save(buffer, "JPEG")
    data = buffer.getvalue()
    return Image.open(io.BytesIO(data[: len(data) // 2]))


def test_a_corrupt_image_raises_and_writes_nothing(tmp_path, truncated_jpeg):
    """Writing an image whose data is truncated raises, and no file is
    left at the path."""
    from dnndatasets.utils import write_jpeg

    path = tmp_path / "stimulus.jpg"

    with pytest.raises(OSError):
        write_jpeg(truncated_jpeg, path)

    assert not path.exists()


def test_a_description_that_is_not_json_raises(tmp_path):
    """Validating a dataset whose description is not JSON raises the
    decoding error."""
    from dnndatasets.bids import validate_bids_structure

    (tmp_path / "dataset_description.json").write_text("{not json")

    with pytest.raises(json.JSONDecodeError):
        validate_bids_structure(tmp_path)


@pytest.fixture
def encrypted_archive(tmp_path):
    """A stored, ZipCrypto-encrypted archive written with `zip`."""
    if which("zip") is None:
        pytest.skip("the `zip` command line tool is not available")
    tree = tmp_path / "tree" / "train" / "0001_man"
    tree.mkdir(parents=True)
    (tree / "a.jpg").write_bytes(b"0001_man/a.jpg" * 64)
    archive = tmp_path / "plain.zip"
    command = ["zip", "-q", "-r", "-0", "-P", _PASSWORD.decode()]
    subprocess.run(
        [*command, str(archive), "train"], cwd=tmp_path / "tree", check=True
    )
    return archive


def _local_fetcher(path):
    """Serve inclusive byte ranges of a local file."""
    data = path.read_bytes()

    def fetch(start, end):
        """Return the bytes from ``start`` to ``end`` inclusive."""
        return data[start : end + 1]

    return fetch, len(data)


def test_a_wrong_password_raises_without_echoing_it(encrypted_archive):
    """Reading an entry with a wrong password raises an error naming
    the entry and not the password, and it is the only error in the
    traceback."""
    from dnndatasets.remote_zip import RemoteZip

    remote = RemoteZip(*_local_fetcher(encrypted_archive))
    entry = next(e for e in remote.entries() if not e.is_dir)

    with pytest.raises((RuntimeError, zipfile.BadZipFile)) as excinfo:
        remote.read(entry, pwd=b"swordfish-hunter2")

    assert entry.name in str(excinfo.value)
    assert "swordfish" not in str(excinfo.value)
    assert excinfo.value.__context__ is None


def _explode(args):
    """Raise RuntimeError as a command that cannot reach the hub."""
    raise RuntimeError("the hub could not be reached")


@pytest.fixture
def failing_list(monkeypatch):
    """Make ``dnndatasets list`` fail and record how the process left.

    The excepthook in place now is restored after the test, and the
    returned list collects each status ``leave`` is called with.
    """
    from dnndatasets.cli import main as cli

    left_with = []
    monkeypatch.setattr(sys, "argv", ["dnndatasets", "list"])
    monkeypatch.setattr(cli, "cmd_list", _explode)
    monkeypatch.setattr(cli, "leave", left_with.append)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    return left_with


def _fail_through_the_console(capsys):
    """Run the console entry point to its failure, then pass the
    failure to the installed excepthook; return what reached stderr."""
    from dnndatasets.cli import main as cli

    with pytest.raises(RuntimeError, match="hub") as excinfo:
        cli.run()
    capsys.readouterr()
    sys.excepthook(excinfo.type, excinfo.value, excinfo.tb)
    return capsys.readouterr().err


def test_the_console_reports_a_failure_in_one_line(
    failing_list, monkeypatch, capsys
):
    """The console entry point reports a failure as one line on
    standard error, with no traceback, and leaves with status 1."""
    from dnndatasets.cli import main as cli

    monkeypatch.delenv(cli.TRACEBACK_VARIABLE, raising=False)

    err = _fail_through_the_console(capsys)

    assert err == "error: the hub could not be reached\n"
    assert failing_list == [1]


def test_the_console_shows_the_traceback_on_request(
    failing_list, monkeypatch, capsys
):
    """With the traceback variable set, the console entry point prints
    the traceback and leaves with status 1."""
    from dnndatasets.cli import main as cli

    monkeypatch.setenv(cli.TRACEBACK_VARIABLE, "1")

    err = _fail_through_the_console(capsys)

    assert "Traceback" in err
    assert "RuntimeError: the hub could not be reached" in err
    assert failing_list == [1]
