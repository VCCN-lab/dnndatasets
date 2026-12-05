"""
Utility functions for dataset downloading.

This module provides common utilities used by dataset downloaders,
including file download with progress tracking, integrity verification,
and archive extraction.
"""

import hashlib
import shutil
import warnings
import zipfile
import tarfile
import gzip
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

# requests and tqdm are required dependencies, so there is no
# branch where they are absent.
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

# Statuses a server answers with when a later attempt can succeed.
_RETRY_STATUSES = (429, 500, 502, 503, 504)


def get_download_cache_dir() -> Path:
    """Get the default download cache directory."""
    # Use XDG-compliant cache directory in user's home
    cache_dir = Path.home() / ".cache" / "dnndatasets" / "downloads"
    # Create directory if it doesn't exist
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def advertised_size(headers: Any) -> int:
    """Return the size the server advertised, or 0 if it cannot be used.

    ``Content-Length`` describes the body as sent. Where the server
    applied transfer compression and the client decompresses, the file
    written is larger than that, so the header says nothing about
    the file's size.
    """
    encoding = str(headers.get("content-encoding", "") or "").lower()
    if encoding and encoding != "identity":
        return 0
    return int(headers.get("content-length", 0) or 0)


def _partial_path(filepath: Path) -> Path:
    """Return the scratch path a transfer writes to before promotion."""
    return filepath.with_name(filepath.name + ".part")


def _discard_partial(partial: Path) -> None:
    """Remove the scratch file left by an interrupted transfer."""
    if partial.is_file():
        partial.unlink()


def _write_chunks(
    chunks,
    handle,
    total_size: int,
    show_progress: bool,
    desc: str,
) -> None:
    """Stream chunks into an open handle, optionally showing progress."""
    if not show_progress:
        for chunk in chunks:
            if chunk:
                handle.write(chunk)
        return

    with tqdm(total=total_size, unit="B", unit_scale=True, desc=desc) as pbar:
        for chunk in chunks:
            if chunk:
                handle.write(chunk)
                pbar.update(len(chunk))


def _finalize_download(
    partial: Path,
    filepath: Path,
    expected_size: int,
    expected_hash: Optional[str],
    hash_algorithm: str,
) -> bool:
    """Check a completed transfer, then move it onto the target path.

    A transfer is promoted to ``filepath`` only once it is known to be
    whole, so the presence of a file at that path means a complete
    copy and a resuming run can rely on it.

    Parameters
    ----------
    partial : Path
        Scratch file holding the bytes just received.
    filepath : Path
        Final path the transfer is promoted to.
    expected_size : int
        Size advertised by the server, or 0 when it advertised none.
    expected_hash : str or None
        Published checksum to compare against, or None to skip the
        comparison.
    hash_algorithm : str
        Algorithm ``expected_hash`` was computed with.

    Returns
    -------
    bool
        True when the transfer was promoted, False when it was
        rejected and discarded.
    """
    written = partial.stat().st_size
    if expected_size and written != expected_size:
        warnings.warn(
            f"Incomplete download of {filepath.name}: got {written} "
            f"bytes, server advertised {expected_size}."
        )
        _discard_partial(partial)
        return False

    if expected_hash and not verify_file_integrity(
        partial, expected_hash, hash_algorithm
    ):
        warnings.warn(
            f"Checksum mismatch for {filepath.name}: does not match "
            f"the published {hash_algorithm} {expected_hash}."
        )
        _discard_partial(partial)
        return False

    partial.replace(filepath)
    return True


class _ScratchFile:
    """Context holding a transfer's scratch file, removed on leaving.

    The scratch file is cleared on entry and removed on exit, so a
    transfer that raises leaves nothing behind. A promoted transfer has
    already been moved onto its target, so the removal finds nothing.
    """

    def __init__(self, partial: Path) -> None:
        """Keep the scratch path."""
        self.partial = partial

    def __enter__(self) -> Path:
        """Clear a scratch file a previous run left, and return its path."""
        _discard_partial(self.partial)
        return self.partial

    def __exit__(self, *exc_info) -> None:
        """Remove the scratch file; an exception passing through goes on."""
        _discard_partial(self.partial)


def _retrying_session(max_retries: int) -> requests.Session:
    """Return a session that makes up to ``max_retries`` attempts.

    Connection failures and the statuses in ``_RETRY_STATUSES`` are
    retried with exponential backoff. After the last attempt the final
    response is returned, so its status raises from
    ``raise_for_status`` with the URL in the message.

    Parameters
    ----------
    max_retries : int
        Total number of attempts, the first included.

    Returns
    -------
    requests.Session
        Session with the retry policy mounted for http and https.
    """
    retry = Retry(
        total=max(max_retries - 1, 0),
        status_forcelist=_RETRY_STATUSES,
        backoff_factor=1,
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def download_file_with_progress(
    url: str,
    filepath: Union[str, Path],
    chunk_size: int = 8192,
    show_progress: bool = True,
    max_retries: int = 3,
    timeout: int = 300,
    headers: Optional[Dict[str, str]] = None,
    expected_hash: Optional[str] = None,
    hash_algorithm: str = "md5",
) -> bool:
    """Download a file from URL with progress tracking.

    Bytes go to a scratch file moved onto ``filepath`` once complete;
    a failed download leaves ``filepath`` as it was.

    Parameters
    ----------
    url, filepath : str or Path
        URL to download from, and the local path to save it to.
    chunk_size, show_progress : int and bool, optional
        Bytes read per chunk (default: 8192), and whether to show a
        progress bar (default: True).
    max_retries, timeout : int, optional
        Maximum number of attempts (default: 3), retried on connection
        failures and on 429, 500, 502, 503 and 504, and the timeout in
        seconds (default: 300).
    headers : Dict[str, str], optional
        Optional HTTP headers.
    expected_hash, hash_algorithm : str, optional
        Published checksum the received bytes must match, and the
        algorithm it was computed with (default: md5).

    Returns
    -------
    bool
        True once the file is in place.

    Raises
    ------
    requests.HTTPError
        When the last attempt answers an error status, naming the URL.
    requests.RequestException
        When the last attempt cannot connect, or a transfer is cut off.
    RuntimeError
        When the received bytes are shorter than advertised or do not
        match ``expected_hash``; the message names the file.
    """
    filepath, partial = _prepare_target(filepath)
    with _retrying_session(max_retries) as session, _ScratchFile(partial):
        accepted = _download_with_requests(
            session,
            url,
            filepath,
            chunk_size,
            show_progress,
            timeout,
            headers or {},
            expected_hash,
            hash_algorithm,
        )
    if not accepted:
        raise RuntimeError(
            f"{filepath.name} fetched from {url} was rejected and not "
            f"saved; the warning above gives the reason."
        )
    return True


def _prepare_target(filepath: Union[str, Path]) -> Tuple[Path, Path]:
    """Create the target's parent directory and name its scratch file.

    Parameters
    ----------
    filepath : str or Path
        Path the download is saved to.

    Returns
    -------
    tuple of Path
        The target path and the scratch path a transfer writes to.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    return filepath, _partial_path(filepath)


def _download_with_requests(
    session: requests.Session,
    url: str,
    filepath: Path,
    chunk_size: int,
    show_progress: bool,
    timeout: int,
    headers: Dict[str, str],
    expected_hash: Optional[str],
    hash_algorithm: str,
) -> bool:
    """Stream one URL into the scratch file and promote it when whole.

    Parameters
    ----------
    session : requests.Session
        Session carrying the retry policy.
    url : str
        URL to download from.
    filepath : Path
        Local path to save the file.
    chunk_size, show_progress, timeout, headers
        As for :func:`download_file_with_progress`.
    expected_hash, hash_algorithm : str or None
        Published checksum to compare the received bytes against, and
        the algorithm it was computed with.

    Returns
    -------
    bool
        True when the file was promoted, False when it was rejected.

    Raises
    ------
    requests.HTTPError
        When the final response has an error status.
    """
    response = session.get(url, headers=headers, stream=True, timeout=timeout)
    response.raise_for_status()

    # Size for progress, and for the completeness check unless the
    # body was compressed in transit
    total_size = advertised_size(response.headers)
    partial = _partial_path(filepath)

    with open(partial, "wb") as handle:
        _write_chunks(
            response.iter_content(chunk_size=chunk_size),
            handle,
            total_size,
            show_progress,
            filepath.name,
        )

    return _finalize_download(
        partial, filepath, total_size, expected_hash, hash_algorithm
    )


def verify_file_integrity(
    filepath: Union[str, Path], expected_hash: str, algorithm: str = "sha256"
) -> bool:
    """
    Verify file integrity using hash comparison.

    Parameters
    ----------
    filepath : str or Path
        Path to the file to verify.
    expected_hash : str
        Expected hash value.
    algorithm : str, optional
        Hash algorithm to use (default: 'sha256').

    Returns
    -------
    bool
        True if file hash matches expected hash, False otherwise.
    """
    # Check if file exists before attempting verification
    if not Path(filepath).exists():
        return False

    # Create hash object with specified algorithm
    hash_obj = hashlib.new(algorithm)
    # Read file in chunks to avoid loading large files into memory
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_obj.update(chunk)

    # Compare computed hash with expected hash (case-insensitive)
    return hash_obj.hexdigest().lower() == expected_hash.lower()


# The first two bytes of every gzip stream.
_GZIP_MAGIC = b"\x1f\x8b"


def _archive_kind(path: Path) -> str:
    """Return which reader an archive's name calls for.

    ``Path.suffix`` is the last suffix only, so ``.tar.gz`` reads as
    ``.gz`` and a tarball was taken for a lone compressed file: it was
    decompressed to a ``.tar`` left sitting in the output directory,
    and reported as extracted.

    Raises
    ------
    ValueError
        For a name this cannot read. Answering False made a caller's
        mistake look like a damaged archive.
    """
    name = path.name.lower()
    if name.endswith(".zip"):
        return "zip"
    if name.endswith((".tar", ".tgz", ".tar.gz", ".tar.bz2", ".tar.xz")):
        return "tar"
    if name.endswith(".gz"):
        return "gzip"
    raise ValueError(
        f"{path.name} is not an archive this reads; it reads .zip, "
        f".tar, .tar.gz, .tgz, .tar.bz2, .tar.xz and .gz."
    )


def _holds_kind(path: Path, kind: str) -> bool:
    """Return whether a file's bytes are an archive of ``kind``.

    Parameters
    ----------
    path : Path
        Archive to check.
    kind : str
        ``"zip"``, ``"tar"`` or ``"gzip"``, as ``_archive_kind`` names it.

    Returns
    -------
    bool
        True when the file opens as that kind of archive.
    """
    if kind == "zip":
        return zipfile.is_zipfile(path)
    if kind == "tar":
        return tarfile.is_tarfile(path)
    with open(path, "rb") as handle:
        return handle.read(len(_GZIP_MAGIC)) == _GZIP_MAGIC


def _extract(archive_path: Path, extract_to: Path, kind: str) -> None:
    """Extract an archive of ``kind`` into ``extract_to``.

    A lone compressed file holds one file and yields one, named after
    the archive without its ``.gz``.
    """
    if kind == "zip":
        with zipfile.ZipFile(archive_path, "r") as zip_ref:
            zip_ref.extractall(extract_to)
    elif kind == "tar":
        with tarfile.open(archive_path, "r:*") as tar_ref:
            tar_ref.extractall(extract_to)
    else:
        output_path = extract_to / archive_path.stem
        with gzip.open(archive_path, "rb") as gz_file:
            with open(output_path, "wb") as out_file:
                shutil.copyfileobj(gz_file, out_file)


def extract_archive(
    archive_path: Union[str, Path],
    extract_to: Union[str, Path],
    remove_archive: bool = False,
) -> bool:
    """
    Extract an archive file.

    The archive is checked before anything is created: its name must
    be one this reads, and its bytes must be an archive of that kind.

    Parameters
    ----------
    archive_path : str or Path
        Path to the archive file.
    extract_to : str or Path
        Directory to extract to.
    remove_archive : bool, optional
        Whether to remove archive after extraction (default: False).

    Returns
    -------
    bool
        True once the archive is extracted.

    Raises
    ------
    FileNotFoundError
        If there is no file at ``archive_path``.
    ValueError
        If the name is not one of the archive formats this reads.
    RuntimeError
        If the bytes are not an archive of the kind the name gives;
        the message names the archive.
    zipfile.BadZipFile, tarfile.ReadError, gzip.BadGzipFile, EOFError
        If the archive opens but a member is damaged or truncated.
    """
    archive_path = Path(archive_path)
    extract_to = Path(extract_to)

    kind = _archive_kind(archive_path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"There is no archive at {archive_path}.")
    if not _holds_kind(archive_path, kind):
        raise RuntimeError(
            f"{archive_path.name} could not be extracted: its bytes are "
            f"not a {kind} archive, so it is damaged or incomplete."
        )
    extract_to.mkdir(parents=True, exist_ok=True)
    _extract(archive_path, extract_to, kind)

    # Only what was extracted is removed.
    if remove_archive:
        archive_path.unlink()

    return True


def ensure_dir(dirpath: Union[str, Path]) -> Path:
    """Ensure directory exists, create if it doesn't.

    Parameters
    ----------
    dirpath : str or Path
        Path to directory.

    Returns
    -------
    Path
        Path object for the directory.
    """
    dirpath = Path(dirpath)
    dirpath.mkdir(parents=True, exist_ok=True)
    return dirpath


def format_bytes(num_bytes: int) -> str:
    """Format bytes into human readable string.

    Parameters
    ----------
    num_bytes : int
        Number of bytes to format.

    Returns
    -------
    str
        Human-readable string representation (e.g., '1.5 MB').
    """
    # Convert bytes to progressively larger units until < 1024
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if num_bytes < 1024.0:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0
    # Handle petabyte scale
    return f"{num_bytes:.1f} PB"


def write_jpeg(
    image: Any,
    path: Union[str, Path],
    quality: Optional[int] = None,
) -> bool:
    """Write one image as a JPEG, reporting whether it could be.

    Something that is not a PIL image, or an image in a mode JPEG
    cannot hold (alpha, palette), is reported as unwritable and no
    file is written, for the caller to count.

    Parameters
    ----------
    image : PIL.Image.Image
        The image to write.
    path : str or Path
        Where to write it.
    quality : int, optional
        JPEG quality. Left to Pillow's default when not given.

    Returns
    -------
    bool
        True when the file was written, False when ``image`` is not an
        image or its mode cannot be held by a JPEG.

    Raises
    ------
    OSError
        When the image data cannot be decoded, as for a truncated
        transfer. No file is left at ``path``.
    """
    from PIL import Image, JpegImagePlugin

    if not isinstance(image, Image.Image):
        return False
    if image.mode not in JpegImagePlugin.RAWMODE:
        return False

    # Corrupt EXIF blocks travel with some hub rows and stop the write.
    image.info.pop("exif", None)
    options = {} if quality is None else {"quality": quality}
    image.save(path, "JPEG", **options)
    return True


def warn_about_skipped(
    skipped: int,
    attempted: int,
    what: str = "images",
) -> None:
    """Warn once about entries that could not be written.

    Nothing is said when none were skipped. One warning carrying the
    count replaces a line printed per entry, which a reader of a long
    download never sees the start of.
    """
    if not skipped:
        return
    warnings.warn(
        f"{skipped} of {attempted} {what} could not be written and "
        f"are not in the set."
    )
