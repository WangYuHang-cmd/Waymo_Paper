"""TFRecord container files: reader and writer that do not need TensorFlow.

A TFRecord file is a plain concatenation of records; there is no file header, trailer or index. One record is

    uint64 little-endian   payload length L, in bytes
    uint32 little-endian   masked CRC-32C of the 8 length bytes
    L bytes                payload (in WOMD: one serialised `Scenario` proto)
    uint32 little-endian   masked CRC-32C of the payload

so a record occupies 16 + L bytes. CRC-32C is the Castagnoli CRC (from google_crc32c) and
masked(crc) = (((crc >> 15) | (crc << 17)) + 0xa282ead8) mod 2**32.

Conventions
- Offsets are 0-based byte offsets from the start of the file. The offset of a record is the offset of the
  first byte of its length field.
- Records are numbered from 0 in file order. That number is the `rec` of `womdcut.scenario.make_uid`.
- Readers take regular files only and use the file size found when the file is opened; a file must not be
  modified while it is being read.
- A damaged file never ends an iteration quietly: truncation and CRC mismatches raise `TFRecordError`.
  Operating-system errors (missing file, permissions, I/O errors) are raised unchanged as `OSError`.
"""
from __future__ import annotations

import contextlib
import io
import os
import secrets
import stat
import struct
from collections.abc import Iterable, Iterator

import google_crc32c

__all__ = ["TFRecordError", "count_records", "iter_records", "masked_crc32c", "write_records"]

_HEADER = struct.Struct("<QI")  # payload length, masked CRC-32C of the 8 length bytes
_CRC = struct.Struct("<I")      # masked CRC-32C of the payload
_MASK_DELTA = 0xA282EAD8


class TFRecordError(Exception):
    """A TFRecord file is truncated or fails a CRC check.

    path    the file, as a string
    offset  byte offset (0-based, from the start of the file) of the first byte of the record in which the
            problem was found, i.e. of that record's length field
    reason  what is wrong, including the 0-based record number
    """

    def __init__(self, path: str | os.PathLike[str], offset: int, reason: str):
        path = os.fspath(path)
        # All three go into Exception.args so that the error survives pickling (worker processes).
        super().__init__(path, offset, reason)
        self.path = path
        self.offset = int(offset)
        self.reason = reason

    def __str__(self) -> str:
        return f"{self.path}: record at byte offset {self.offset}: {self.reason}"


def masked_crc32c(data: bytes) -> int:
    """Masked CRC-32C of `data` as stored in TFRecord files: an integer in [0, 2**32)."""
    crc = google_crc32c.value(data)
    # (crc >> 15) | (crc << 17) is a 32-bit rotation once reduced mod 2**32; the bits that Python's unbounded
    # left shift puts above bit 31 cannot influence the low 32 bits of the sum.
    return (((crc >> 15) | (crc << 17)) + _MASK_DELTA) & 0xFFFFFFFF


def _regular_file_size(fd: int, path: str) -> int:
    """Size in bytes of the open file `fd`; refuses anything that is not a regular file (pipes, devices)."""
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{path}: not a regular file")
    return st.st_size


def _payload_length(header: bytes, path: str, offset: int, index: int, size: int) -> int:
    """Validate the header of record number `index`, which starts at byte `offset` of a file of `size` bytes.

    `header` is what a read of 12 bytes at `offset` returned. Returns the payload length in bytes. Raises
    TFRecordError if the header is incomplete, if the length CRC does not match, or if the record (payload
    and payload CRC included) would extend past the end of the file.
    """
    if len(header) < _HEADER.size:
        raise TFRecordError(path, offset, f"record {index}: truncated header ({len(header)} of {_HEADER.size} bytes)")
    length, stored = _HEADER.unpack(header)
    computed = masked_crc32c(header[:8])
    if stored != computed:
        raise TFRecordError(
            path, offset,
            f"record {index}: corrupted length field (length CRC stored {stored:#010x}, computed {computed:#010x})")
    left = size - offset - _HEADER.size
    if length + _CRC.size > left:
        raise TFRecordError(
            path, offset,
            f"record {index}: truncated (payload of {length} bytes and its CRC need {length + _CRC.size} bytes, "
            f"{left} left in the file)")
    return length


def iter_records(path: str | os.PathLike[str], *, check_data_crc: bool = True,
                 chunk_bytes: int = 32 << 20) -> Iterator[bytes]:
    """Yield the payload of every record of a TFRecord file, in file order (record numbers 0, 1, ...).

    The file is read front to back, every byte once, with read requests of `chunk_bytes` bytes (sequential
    read-ahead is requested from the kernel): a 1 GB shard on a slow disk is neither loaded whole nor read
    with many small requests. A payload that lies inside the chunk held in memory is copied out of it; one
    that crosses a chunk boundary or is larger than a chunk is completed by reading straight into its own
    bytes object. Memory in use is therefore one chunk plus the record being returned, in addition to
    whatever records the caller keeps.

    The length CRC of every record is checked; the payload CRC is checked when `check_data_crc` is true.
    The presence of the 4 payload-CRC bytes is required either way. An empty file yields nothing.

    Raises TFRecordError for a truncated file, a corrupted length and, when checked, a corrupted payload, after
    the intact records in front of the damage have been yielded; ValueError if `path` is not a regular file or
    `chunk_bytes` < 1. This is a generator: the file is opened, and any of these errors raised, only when the
    iterator is advanced. The file is closed when the iterator is exhausted, fails, or is closed.
    """
    if chunk_bytes < 1:
        raise ValueError(f"chunk_bytes must be at least 1, got {chunk_bytes}")
    path = os.fspath(path)
    with open(path, "rb", buffering=0) as raw:
        size = _regular_file_size(raw.fileno(), path)
        if hasattr(os, "posix_fadvise"):
            with contextlib.suppress(OSError):  # advisory only; some file systems do not support it
                os.posix_fadvise(raw.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
        # BufferedReader does the chunking. It refills its buffer with one raw read of buffer_size bytes, and
        # read(n) returns exactly n bytes unless the file ends first. When the n bytes are not all in the
        # buffer it allocates the result once and reads the missing part into it, so a record that crosses a
        # chunk boundary, or is larger than a chunk, is never held twice.
        with io.BufferedReader(raw, buffer_size=max(1, min(chunk_bytes, size))) as f:
            offset = 0
            index = 0
            while offset < size:
                length = _payload_length(f.read(_HEADER.size), path, offset, index, size)
                payload = f.read(length)
                footer = f.read(_CRC.size)
                if len(payload) != length or len(footer) != _CRC.size:
                    # _payload_length established that the record fits in the file as it was when opened.
                    raise TFRecordError(path, offset, f"record {index}: file ended early (it shrank while being read)")
                if check_data_crc:
                    (stored,) = _CRC.unpack(footer)
                    computed = masked_crc32c(payload)
                    if stored != computed:
                        raise TFRecordError(
                            path, offset,
                            f"record {index}: corrupted payload of {length} bytes "
                            f"(payload CRC stored {stored:#010x}, computed {computed:#010x})")
                yield payload
                offset += _HEADER.size + length + _CRC.size
                index += 1


def count_records(path: str | os.PathLike[str]) -> int:
    """Number of records in a TFRecord file, found by reading each 12-byte header and seeking over the payload.

    Only the length CRCs are checked: payloads and payload CRCs are not read, so payload corruption goes
    unnoticed here. Raises TFRecordError for a corrupted length and for a file that ends inside a record
    (anywhere in its header, payload or payload CRC); ValueError if `path` is not a regular file.

    Cost: one small read per record at a new position. That is far cheaper than reading the file when it is
    cached, but on storage where every request is slow it can take as long as a full iter_records pass.
    """
    path = os.fspath(path)
    count = 0
    offset = 0
    with open(path, "rb") as f:
        size = _regular_file_size(f.fileno(), path)
        while offset < size:
            f.seek(offset)
            length = _payload_length(f.read(_HEADER.size), path, offset, count, size)
            offset += _HEADER.size + length + _CRC.size
            count += 1
    return count


def write_records(path: str | os.PathLike[str], records: Iterable[bytes]) -> int:
    """Write `records` (payloads, in order) to a TFRecord file at `path` and return the number written.

    The write is atomic: the data goes to a temporary file in the same directory, is flushed to disk with
    fsync, and only then replaces `path` with os.replace. At no time does `path` name a partly written file;
    if anything fails, including an exception raised by the `records` iterable, the temporary file is removed
    and an existing `path` is left as it was. An empty iterable produces an empty file.

    Every record must be a `bytes` object (TypeError otherwise).
    """
    path = os.fspath(path)
    directory, name = os.path.split(path)
    # Hidden name, so that a file left behind by a killed process cannot be mistaken for a shard.
    tmp = os.path.join(directory, f".{name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    count = 0
    f = open(tmp, "xb")  # exclusive creation: never reuses an existing file
    try:
        with f:
            for payload in records:
                if not isinstance(payload, bytes):
                    raise TypeError(f"record {count} is {type(payload).__name__}, expected bytes")
                length = len(payload).to_bytes(8, "little")
                f.write(length + _CRC.pack(masked_crc32c(length)))
                f.write(payload)
                f.write(_CRC.pack(masked_crc32c(payload)))
                count += 1
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
    return count
