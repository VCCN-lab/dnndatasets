"""Read selected entries out of a ZIP archive over HTTP range requests.

Some datasets ship as a single very large archive with no per-category
download. Fetching the central directory once and then only the byte
ranges of the wanted entries makes a small subset cost a small
download.

This works when two things hold, both of which are checked: the
server honours range requests, and the entries are stored
uncompressed, so a byte range is the file itself.

Encrypted entries are decrypted through :mod:`zipfile`. The fetched
bytes are wrapped in a one-entry archive in memory and handed to the
standard library with the password. The credential never reaches a
subprocess argument list.
"""

import io
import struct
import zipfile
from dataclasses import dataclass
from typing import Callable, List, Optional

from .utils import requests

# Signatures and the fixed sizes of the records they introduce.
_CENTRAL_SIG = b"PK\x01\x02"
_EOCD_SIG = b"PK\x05\x06"
_ZIP64_EOCD_SIG = b"PK\x06\x06"
_ZIP64_LOCATOR_SIG = b"PK\x06\x07"

_EOCD_SIZE = 22
_CENTRAL_HEADER_SIZE = 46
_LOCAL_HEADER_SIZE = 30

# Compression methods one entry's own bytes are enough to
# decode. Others need data outside the entry, so a byte range
# cannot serve them.
_READABLE_METHODS = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)

# How much of the tail to read when looking for the end-of-directory
# record. The comment field it may hide behind is at most 64 KiB.
_TAIL_SIZE = 66 * 1024

_FLAG_ENCRYPTED = 0x1
_FLAG_DATA_DESCRIPTOR = 0x8

Fetcher = Callable[[int, int], bytes]


@dataclass(frozen=True)
class ZipEntry:
    """One entry, as described by the archive's central directory."""

    name: str
    header_offset: int
    compress_size: int
    file_size: int
    compress_type: int
    flag_bits: int
    crc: int

    @property
    def is_dir(self) -> bool:
        """Whether the entry is a directory."""
        return self.name.endswith("/")

    @property
    def is_encrypted(self) -> bool:
        """Whether the entry's bytes are encrypted."""
        return bool(self.flag_bits & _FLAG_ENCRYPTED)


def http_range_fetcher(
    url: str, timeout: int = 300, headers: Optional[dict] = None
) -> Fetcher:
    """Return a fetcher serving byte ranges of ``url`` over HTTP.

    Raises
    ------
    RuntimeError
        When the requests library is unavailable, or the server
        answers a range request with the whole file.
    """

    def fetch(start: int, end: int) -> bytes:
        """Return the bytes of one range of the remote archive.

        Raises if the server does not answer 206 Partial Content.
        """
        merged = dict(headers or {})
        merged["Range"] = f"bytes={start}-{end}"
        response = requests.get(url, headers=merged, timeout=timeout)
        response.raise_for_status()
        if response.status_code != 206:
            raise RuntimeError(
                f"{url} answered a range request with status "
                f"{response.status_code}; partial downloads need 206, so "
                f"it does not support them."
            )
        return response.content

    return fetch


def remote_size(url: str, timeout: int = 300) -> int:
    """Return the size of ``url`` in bytes, without downloading it."""
    response = requests.head(url, timeout=timeout, allow_redirects=True)
    response.raise_for_status()
    length = response.headers.get("content-length")
    if not length:
        raise RuntimeError(
            f"{url} did not report a content-length, so the archive's "
            f"directory cannot be located."
        )
    return int(length)


class RemoteZip:
    """A ZIP archive read through ranged fetches.

    Parameters
    ----------
    fetch
        Callable taking inclusive ``(start, end)`` byte offsets and
        returning those bytes.
    size
        Total size of the archive in bytes.
    """

    def __init__(self, fetch: Fetcher, size: int) -> None:
        """Keep the range fetcher and the archive size; the central
        directory is read on first use.
        """
        self._fetch = fetch
        self._size = size
        self._entries: Optional[List[ZipEntry]] = None

    def entries(self) -> List[ZipEntry]:
        """Return every entry, reading the directory once and caching it."""
        if self._entries is None:
            offset, count = self._locate_directory()
            end = min(offset + self._directory_span(offset), self._size - 1)
            self._entries = _parse_central_directory(
                self._fetch(offset, end), count
            )
        return self._entries

    def read(self, entry: ZipEntry, pwd: Optional[bytes] = None) -> bytes:
        """Return one entry's contents, fetching only its own bytes.

        Stored and deflated entries are both read: the entry is served
        to ``zipfile`` as an archive of its own, which inflates it.
        Error messages name the entry and never the password.

        Raises
        ------
        RuntimeError
            When the entry is encrypted and no password is given, when
            its compression method cannot be read from a byte range,
            or, raised by :mod:`zipfile`, when the password is wrong.
        zipfile.BadZipFile
            Raised by :mod:`zipfile` when the contents fail their CRC
            check. ZipCrypto checks a password against a single byte,
            so about one wrong password in 256 gets past that check and
            fails here; damaged bytes fail here too.
        """
        if entry.compress_type not in _READABLE_METHODS:
            raise RuntimeError(
                f"{entry.name} uses compression method "
                f"{entry.compress_type}, which cannot be read from a byte "
                f"range; stored and deflated entries can."
            )
        if entry.is_encrypted and not pwd:
            raise RuntimeError(
                f"{entry.name} is encrypted and no password was supplied."
            )

        local_header, payload = self._fetch_payload(entry)
        single = _single_entry_archive(entry, local_header, payload)
        with zipfile.ZipFile(io.BytesIO(single)) as archive:
            return archive.read(entry.name, pwd=pwd)

    def _fetch_payload(self, entry: ZipEntry) -> tuple:
        """Fetch an entry's local header and its stored bytes.

        The header is returned unmodified. Its
        flag bits and modification time decide which byte ZipCrypto
        checks the password against, so altering either makes a correct
        password look wrong.
        """
        probe = self._fetch(
            entry.header_offset,
            entry.header_offset + _LOCAL_HEADER_SIZE - 1,
        )
        name_len, extra_len = struct.unpack_from("<HH", probe, 26)
        header_len = _LOCAL_HEADER_SIZE + name_len + extra_len
        block = self._fetch(
            entry.header_offset,
            entry.header_offset + header_len + entry.compress_size - 1,
        )
        return block[:header_len], block[header_len:]

    def _directory_span(self, offset: int) -> int:
        """Bytes from the directory's start to the end of the archive."""
        return self._size - offset

    def _locate_directory(self) -> tuple:
        """Return the central directory's offset and entry count."""
        tail_start = max(0, self._size - _TAIL_SIZE)
        tail = self._fetch(tail_start, self._size - 1)

        index = tail.rfind(_EOCD_SIG)
        if index < 0:
            raise RuntimeError(
                "No end-of-central-directory record was found, so this "
                "does not look like a ZIP archive."
            )
        count, offset = (
            struct.unpack_from("<H", tail, index + 10)[0],
            struct.unpack_from("<I", tail, index + 16)[0],
        )

        locator = tail.rfind(_ZIP64_LOCATOR_SIG, 0, index)
        if locator >= 0:
            zip64_offset = struct.unpack_from("<Q", tail, locator + 8)[0]
            count, offset = self._read_zip64_directory(zip64_offset)
        return offset, count

    def _read_zip64_directory(self, zip64_offset: int) -> tuple:
        """Return entry count and directory offset from a ZIP64 record."""
        record = self._fetch(zip64_offset, zip64_offset + 55)
        if record[:4] != _ZIP64_EOCD_SIG:
            raise RuntimeError(
                "The ZIP64 locator pointed at something other than a "
                "ZIP64 end-of-central-directory record."
            )
        count = struct.unpack("<Q", record[32:40])[0]
        offset = struct.unpack("<Q", record[48:56])[0]
        return count, offset


def _parse_central_directory(blob: bytes, count: int) -> List[ZipEntry]:
    """Turn raw central directory bytes into entries."""
    entries: List[ZipEntry] = []
    cursor = 0
    while len(entries) < count and cursor + _CENTRAL_HEADER_SIZE <= len(blob):
        sig_end = cursor + 4
        if bytes(blob[cursor:sig_end]) != _CENTRAL_SIG:
            break
        flag_bits, method = struct.unpack_from("<HH", blob, cursor + 8)
        crc, csize, usize = struct.unpack_from("<III", blob, cursor + 16)
        name_len, extra_len, comment_len = struct.unpack_from(
            "<HHH", blob, cursor + 28
        )
        header_offset = struct.unpack_from("<I", blob, cursor + 42)[0]

        name_start = cursor + _CENTRAL_HEADER_SIZE
        name_end = name_start + name_len
        name = blob[name_start:name_end].decode("utf-8", "replace")
        extra_end = name_end + extra_len
        extra = blob[name_end:extra_end]
        csize, usize, header_offset = _apply_zip64_extra(
            extra, csize, usize, header_offset
        )

        entries.append(
            ZipEntry(
                name=name,
                header_offset=header_offset,
                compress_size=csize,
                file_size=usize,
                compress_type=method,
                flag_bits=flag_bits,
                crc=crc,
            )
        )
        cursor = name_start + name_len + extra_len + comment_len
    return entries


def _apply_zip64_extra(
    extra: bytes, csize: int, usize: int, header_offset: int
) -> tuple:
    """Replace any 0xFFFFFFFF placeholders from the ZIP64 extra field."""
    cursor = 0
    while cursor + 4 <= len(extra):
        field_id, field_len = struct.unpack_from("<HH", extra, cursor)
        body_start = cursor + 4
        body_end = body_start + field_len
        body = extra[body_start:body_end]
        if field_id == 0x0001:
            values = list(struct.unpack_from(f"<{len(body) // 8}Q", body, 0))
            if usize == 0xFFFFFFFF and values:
                usize = values.pop(0)
            if csize == 0xFFFFFFFF and values:
                csize = values.pop(0)
            if header_offset == 0xFFFFFFFF and values:
                header_offset = values.pop(0)
            break
        cursor += 4 + field_len
    return csize, usize, header_offset


def _single_entry_archive(
    entry: ZipEntry, local_header: bytes, payload: bytes
) -> bytes:
    """Wrap one entry's bytes in a minimal archive zipfile can open.

    The local header is reused untouched: its flag bits and mod time
    select which byte ZipCrypto compares the password against, so a
    rebuilt header turns a correct password into a wrong one.

    Sizes go in the central directory instead, which is where zipfile
    reads them and which stays correct even for archives written in
    streaming mode, where the local sizes are zero.
    """
    name = entry.name.encode("utf-8")

    central = struct.pack(
        "<4sHHHHHHIIIHHHHHII",
        _CENTRAL_SIG,
        20,
        20,
        entry.flag_bits,
        entry.compress_type,
        struct.unpack_from("<H", local_header, 10)[0],
        struct.unpack_from("<H", local_header, 12)[0],
        entry.crc,
        entry.compress_size,
        entry.file_size,
        len(name),
        0,
        0,
        0,
        0,
        0,
        0,
    )
    central += name

    body = local_header + payload
    eocd = struct.pack(
        "<4sHHHHIIH",
        _EOCD_SIG,
        0,
        0,
        1,
        1,
        len(central),
        len(body),
        0,
    )
    return body + central + eocd
