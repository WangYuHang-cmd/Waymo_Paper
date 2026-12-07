"""Tests for womdcut.tfrecord on small synthetic files written to tmp_path (no TensorFlow, no WOMD data).

The expected bytes come from a reference encoder defined here, which shares no code with womdcut.tfrecord:
a bit-by-bit CRC-32C, the CRC mask written as an explicit rotation, and int.to_bytes for the integers.
Offsets are 0-based byte offsets from the start of the file; record numbers are 0-based.
"""
from __future__ import annotations

import io
import os
import pickle
import tempfile
import time
import tracemalloc

import google_crc32c
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from womdcut import tfrecord
from womdcut.tfrecord import TFRecordError, count_records, iter_records, masked_crc32c, write_records

# Hypothesis caches the constants it finds in local modules under <cwd>/.hypothesis, which is inside the
# repository when pytest is started there. It looks the location up when the first hypothesis test runs, so
# unless the environment already names one, point it at the system temporary directory here.
os.environ.setdefault("HYPOTHESIS_STORAGE_DIRECTORY",
                      os.path.join(tempfile.gettempdir(), f"womdcut-hypothesis-{os.getuid()}"))

# database=None: no example database on disk either.
HYP = settings(max_examples=60, deadline=None, database=None,
               suppress_health_check=[HealthCheck.function_scoped_fixture])

CHUNKS = (1, 2, 3, 7, 12, 13, 16, 64, 1000, 32 << 20)

# Two empty payloads, payloads shorter and longer than the tiny chunk sizes used below. 158 bytes encoded.
SMALL = [b"", b"abc", bytes(range(70)), b"", b"tail!"]


# ---- reference implementation (independent of womdcut.tfrecord) --------------------------------------------
def crc32c_bitwise(data: bytes) -> int:
    """CRC-32C (Castagnoli) from its definition: reflected polynomial 0x82F63B78, initial value and final XOR
    0xFFFFFFFF. One bit at a time, so only for short inputs."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
    return crc ^ 0xFFFFFFFF


def mask_by_rotation(crc: int) -> int:
    """TFRecord CRC mask as a rotation of the 32-bit string right by 15 places, then addition mod 2**32."""
    bits = f"{crc:032b}"
    return (int(bits[-15:] + bits[:-15], 2) + 0xA282EAD8) % (1 << 32)


def encode(records: list[bytes], crc=google_crc32c.value) -> bytes:
    """Reference encoding of a TFRecord file. `crc` is the CRC-32C function: google_crc32c by default (fast;
    test_crc32c_known_answers ties it to crc32c_bitwise), or crc32c_bitwise for full independence."""
    out = bytearray()
    for payload in records:
        length = len(payload).to_bytes(8, "little")
        out += length + mask_by_rotation(crc(length)).to_bytes(4, "little")
        out += payload + mask_by_rotation(crc(payload)).to_bytes(4, "little")
    return bytes(out)


def record_starts(records: list[bytes]) -> list[int]:
    """Byte offset of every record, followed by the file size (len(records) + 1 values)."""
    starts = [0]
    for payload in records:
        starts.append(starts[-1] + 16 + len(payload))
    return starts


def byte_regions(records: list[bytes]) -> list[tuple[int, str]]:
    """For every byte of the encoded file: (record number, part of the record the byte belongs to)."""
    where: list[tuple[int, str]] = []
    for k, payload in enumerate(records):
        where += [(k, "length")] * 8 + [(k, "length_crc")] * 4
        where += [(k, "payload")] * len(payload) + [(k, "payload_crc")] * 4
    return where


def read_until_error(path, **kwargs) -> tuple[list[bytes], TFRecordError | None]:
    """Records yielded before iteration ended, and the TFRecordError that ended it (None for a clean end)."""
    got: list[bytes] = []
    try:
        for payload in iter_records(path, **kwargs):
            got.append(payload)
    except TFRecordError as err:
        return got, err
    return got, None


def random_records(rng: np.random.Generator, n: int, max_len: int) -> list[bytes]:
    """n random payloads: about a fifth empty, a fifth of 1..20 bytes, the rest of 0..max_len bytes."""
    kind = rng.integers(0, 5, n)
    sizes = np.where(kind == 0, 0, np.where(kind == 1, rng.integers(1, 21, n), rng.integers(0, max_len + 1, n)))
    return [rng.bytes(int(s)) for s in sizes]


# ---- CRC and mask ------------------------------------------------------------------------------------------
def test_crc32c_known_answers():
    assert google_crc32c.value(b"123456789") == 0xE3069283  # the standard check value of CRC-32C
    assert crc32c_bitwise(b"123456789") == 0xE3069283
    rfc3720 = {  # iSCSI test vectors, RFC 3720 appendix B.4
        bytes(32): 0x8A9136AA,
        b"\xff" * 32: 0x62A8AB43,
        bytes(range(32)): 0x46DD794E,
        bytes(range(31, -1, -1)): 0x113FDB5C,
    }
    for data, expected in rfc3720.items():
        assert google_crc32c.value(data) == expected
        assert crc32c_bitwise(data) == expected
    rng = np.random.default_rng(1)
    for n in (0, 1, 7, 8, 9, 63, 64, 65, 1000):
        data = rng.bytes(n)
        assert google_crc32c.value(data) == crc32c_bitwise(data)


def test_mask_known_answer():
    crc = 0xE3069283
    # By hand: crc >> 15 = 0x0001C60D; the low 15 bits 0x1283 moved to the top give 0x25060000; the rotation
    # is 0x2507C60D; adding 0xA282EAD8 gives 0xC78AB0E5 (no carry out of bit 31).
    assert masked_crc32c(b"123456789") == 0xC78AB0E5
    assert mask_by_rotation(crc) == 0xC78AB0E5
    assert masked_crc32c(b"") == 0xA282EAD8  # the CRC of nothing is 0, and rotating 0 gives 0


def test_mask_matches_independent_computations():
    rng = np.random.default_rng(2)
    wrapped = 0
    for n in range(200):
        data = rng.bytes(n)
        crc = crc32c_bitwise(data)
        # third formulation: C-style uint32 arithmetic, where the shift and the sum wrap by themselves
        c = np.array([crc], dtype=np.uint32)
        as_uint32 = int((((c >> np.uint32(15)) | (c << np.uint32(17))) + np.uint32(0xA282EAD8))[0])
        assert masked_crc32c(data) == mask_by_rotation(crc) == as_uint32
        wrapped += mask_by_rotation(crc) < 0xA282EAD8
    assert 0 < wrapped < 200  # the sample has sums that overflow 32 bits and sums that do not


# ---- exact bytes -------------------------------------------------------------------------------------------
GOLDEN_RECORDS = [b"", b"123456789"]
GOLDEN_HEX = (
    "0000000000000000" "29039807" "" "d8ea82a2"                    # empty payload: its masked CRC is the mask constant
    "0900000000000000" "37f97139" "313233343536373839" "e5b08ac7"  # payload CRC 0xC78AB0E5, little-endian
)


def test_writer_produces_the_documented_bytes(tmp_path):
    path = tmp_path / "golden.tfrecord"
    assert write_records(path, GOLDEN_RECORDS) == 2
    assert path.read_bytes().hex() == GOLDEN_HEX
    assert encode(GOLDEN_RECORDS, crc=crc32c_bitwise).hex() == GOLDEN_HEX

    rng = np.random.default_rng(3)
    records = random_records(rng, 40, 300)
    assert write_records(path, records) == 40
    assert path.read_bytes() == encode(records, crc=crc32c_bitwise)


def test_reader_decodes_the_documented_bytes(tmp_path):
    path = tmp_path / "golden.tfrecord"
    path.write_bytes(bytes.fromhex(GOLDEN_HEX))
    for chunk in CHUNKS:
        assert list(iter_records(path, chunk_bytes=chunk)) == GOLDEN_RECORDS
    assert count_records(path) == 2


# ---- round trips -------------------------------------------------------------------------------------------
def test_empty_file(tmp_path):
    path = tmp_path / "empty.tfrecord"
    path.write_bytes(b"")
    assert list(iter_records(path)) == []
    assert list(iter_records(path, check_data_crc=False, chunk_bytes=1)) == []
    assert count_records(path) == 0

    path.unlink()
    assert write_records(path, []) == 0
    assert path.read_bytes() == b""
    assert list(iter_records(path)) == []
    assert count_records(path) == 0


@pytest.mark.parametrize("payload", [b"", b"\x00", b"hello", bytes(range(256)) * 3],
                         ids=["empty", "nul", "short", "768b"])
def test_single_record(tmp_path, payload):
    path = tmp_path / "one.tfrecord"
    assert write_records(path, [payload]) == 1
    assert path.stat().st_size == 16 + len(payload)
    for chunk in CHUNKS:
        for check in (True, False):
            got = list(iter_records(path, check_data_crc=check, chunk_bytes=chunk))
            assert got == [payload]
            assert type(got[0]) is bytes
    assert count_records(path) == 1


@pytest.mark.parametrize("chunk", CHUNKS)
def test_many_records_of_random_sizes(tmp_path, chunk):
    rng = np.random.default_rng(chunk)
    records = random_records(rng, 80, 300)
    sizes = [len(r) for r in records]
    assert 0 in sizes and max(sizes) > 64  # zero-length payloads, and payloads larger than the small chunks
    path = tmp_path / "many.tfrecord"
    assert write_records(path, records) == len(records)
    assert path.stat().st_size == sum(sizes) + 16 * len(records)
    assert list(iter_records(path, chunk_bytes=chunk)) == records
    assert list(iter_records(path, check_data_crc=False, chunk_bytes=chunk)) == records
    assert count_records(path) == len(records)


def test_default_chunk_size(tmp_path):
    rng = np.random.default_rng(4)
    records = random_records(rng, 30, 5000)
    path = tmp_path / "default.tfrecord"
    write_records(path, records)
    assert list(iter_records(path)) == records


def test_record_parts_split_across_chunks(tmp_path):
    """With 64-byte chunks, move the second record through every alignment relative to the chunk boundaries,
    so that the length field, the length CRC and the payload CRC are each cut by a boundary in turn."""
    chunk = 64
    path = tmp_path / "split.tfrecord"

    def is_split(first: int, last: int) -> bool:  # bytes first..last (inclusive) lie in different chunks
        return first // chunk != last // chunk

    split = {"length": 0, "length_crc": 0, "header": 0, "payload_crc": 0}
    for k in range(140):
        records = [bytes([k]) * k, b"second", b"", b"third" * 30]
        path.write_bytes(encode(records))
        start = 16 + k  # offset of the second record
        split["length"] += is_split(start, start + 7)
        split["length_crc"] += is_split(start + 8, start + 11)
        split["header"] += is_split(start, start + 11)
        split["payload_crc"] += is_split(start - 4, start - 1)  # payload CRC of the first record
        assert list(iter_records(path, chunk_bytes=chunk)) == records, k
        assert list(iter_records(path, check_data_crc=False, chunk_bytes=chunk)) == records, k
        assert count_records(path) == len(records), k
    # e.g. k = 44: the second header occupies bytes 60..71, with the boundary at 64 in the middle of its length
    assert is_split(16 + 44, 16 + 44 + 7)
    assert all(n > 0 for n in split.values()), split


# ---- corruption --------------------------------------------------------------------------------------------
def test_payload_corruption_detected_exactly_when_checked(tmp_path):
    path = tmp_path / "bad.tfrecord"
    starts = record_starts(SMALL)
    blob = bytearray(encode(SMALL))
    pos = starts[2] + 12 + 30  # a byte in the middle of the 70-byte payload of record 2
    blob[pos] ^= 0x04
    path.write_bytes(blob)
    damaged = list(SMALL)
    damaged[2] = bytes(blob[starts[2] + 12:starts[2] + 12 + 70])
    assert damaged[2] != SMALL[2]

    for chunk in (7, 64, 32 << 20):
        got, err = read_until_error(path, check_data_crc=True, chunk_bytes=chunk)
        assert got == SMALL[:2]
        assert err is not None and err.offset == starts[2] and err.path == str(path)

        got, err = read_until_error(path, check_data_crc=False, chunk_bytes=chunk)
        assert err is None
        assert got == damaged  # the damaged payload is handed out as it is on disk
    assert count_records(path) == len(SMALL)  # payloads are not read


def test_payload_crc_corruption_detected_exactly_when_checked(tmp_path):
    path = tmp_path / "bad.tfrecord"
    starts = record_starts(SMALL)
    blob = bytearray(encode(SMALL))
    blob[starts[3] - 1] ^= 0x80  # last byte of the payload CRC of record 2
    path.write_bytes(blob)

    got, err = read_until_error(path, check_data_crc=True)
    assert got == SMALL[:2]
    assert err is not None and err.offset == starts[2]

    got, err = read_until_error(path, check_data_crc=False)
    assert err is None and got == SMALL
    assert count_records(path) == len(SMALL)


@pytest.mark.parametrize("part, byte", [("length", 0), ("length", 7), ("length_crc", 8), ("length_crc", 11)])
@pytest.mark.parametrize("check", [True, False])
def test_length_corruption_always_detected(tmp_path, part, byte, check):
    path = tmp_path / "bad.tfrecord"
    starts = record_starts(SMALL)
    blob = bytearray(encode(SMALL))
    blob[starts[2] + byte] ^= 0x01  # in the header of record 2
    path.write_bytes(blob)

    for chunk in (7, 64, 32 << 20):
        got, err = read_until_error(path, check_data_crc=check, chunk_bytes=chunk)
        assert got == SMALL[:2]
        assert err is not None and err.offset == starts[2] and err.path == str(path)
    with pytest.raises(TFRecordError) as info:
        count_records(path)
    assert info.value.offset == starts[2]


def test_every_single_byte_corruption(tmp_path):
    """Damage each byte of a small file in turn. A CRC-32 detects every error confined to one byte, so the
    outcome is fully determined by the part of the record that holds the byte."""
    path = tmp_path / "bad.tfrecord"
    blob = encode(SMALL)
    starts = record_starts(SMALL)
    where = byte_regions(SMALL)
    assert len(where) == len(blob) == 158
    for pos, (k, part) in enumerate(where):
        for xor in (0x01, 0x80):
            bad = bytearray(blob)
            bad[pos] ^= xor
            path.write_bytes(bad)
            header_damage = part in ("length", "length_crc")
            for chunk in (5, 32 << 20):
                got, err = read_until_error(path, check_data_crc=True, chunk_bytes=chunk)
                assert got == SMALL[:k], (pos, part)
                assert err is not None and err.offset == starts[k], (pos, part)

                got, err = read_until_error(path, check_data_crc=False, chunk_bytes=chunk)
                if header_damage:
                    assert got == SMALL[:k], (pos, part)
                    assert err is not None and err.offset == starts[k], (pos, part)
                else:
                    expected = list(SMALL)
                    expected[k] = bytes(bad[starts[k] + 12:starts[k] + 12 + len(SMALL[k])])
                    assert (expected[k] != SMALL[k]) == (part == "payload")
                    assert err is None and got == expected, (pos, part)
            if header_damage:
                with pytest.raises(TFRecordError) as info:
                    count_records(path)
                assert info.value.offset == starts[k], (pos, part)
            else:
                assert count_records(path) == len(SMALL), (pos, part)


@pytest.mark.parametrize("claimed", [1, 5, 1 << 40, (1 << 63) - 1, 1 << 63, (1 << 64) - 1])
def test_length_larger_than_the_rest_of_the_file(tmp_path, claimed):
    """A header whose length CRC is VALID but whose payload cannot be in the file: reported as truncation,
    without trying to allocate the claimed number of bytes."""
    length = claimed.to_bytes(8, "little")
    header = length + mask_by_rotation(google_crc32c.value(length)).to_bytes(4, "little")
    intact = encode([b"ok"])
    path = tmp_path / "bad.tfrecord"
    path.write_bytes(intact + header + bytes(4))  # 4 bytes follow the header: room for a payload CRC only
    for check in (True, False):
        got, err = read_until_error(path, check_data_crc=check)
        assert got == [b"ok"]
        assert err is not None and err.offset == len(intact)
    with pytest.raises(TFRecordError) as info:
        count_records(path)
    assert info.value.offset == len(intact)


def test_zero_filled_tail_is_rejected(tmp_path):
    """A preallocated or sparse partial download continues with zero bytes where data is missing. Zero bytes
    are not a record: the masked CRC of a zero length is not zero."""
    path = tmp_path / "sparse.tfrecord"
    intact = encode(SMALL[:3])
    for zeros in (1, 11, 12, 16, 500):
        path.write_bytes(intact + bytes(zeros))
        for check in (True, False):
            got, err = read_until_error(path, check_data_crc=check, chunk_bytes=64)
            assert got == SMALL[:3]
            assert err is not None and err.offset == len(intact)
        with pytest.raises(TFRecordError) as info:
            count_records(path)
        assert info.value.offset == len(intact)


# ---- truncation --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("part", ["length", "length_crc", "payload", "payload_crc"])
@pytest.mark.parametrize("k", [1, 2, 4], ids=["second", "middle", "last"])
def test_truncation_inside_each_part_of_a_record(tmp_path, part, k):
    starts = record_starts(SMALL)
    n = len(SMALL[k])
    assert n >= 3
    cut = starts[k] + {"length": 3, "length_crc": 10, "payload": 12 + n // 2, "payload_crc": 12 + n + 2}[part]
    assert byte_regions(SMALL)[cut] == (k, part)  # the first missing byte belongs to that part
    path = tmp_path / "cut.tfrecord"
    path.write_bytes(encode(SMALL)[:cut])

    for check in (True, False):
        for chunk in (1, 7, 64, 32 << 20):
            got, err = read_until_error(path, check_data_crc=check, chunk_bytes=chunk)
            assert got == SMALL[:k]
            assert err is not None and err.offset == starts[k] and err.path == str(path)
    with pytest.raises(TFRecordError) as info:
        count_records(path)
    assert info.value.offset == starts[k]


def test_truncation_at_every_byte(tmp_path):
    path = tmp_path / "cut.tfrecord"
    blob = encode(SMALL)
    starts = record_starts(SMALL)
    for cut in range(len(blob) + 1):
        path.write_bytes(blob[:cut])
        complete = sum(end <= cut for end in starts[1:])  # records that lie entirely before the cut
        between_records = cut in starts
        for check in (True, False):
            for chunk in (1, 7, 64, 32 << 20):
                got, err = read_until_error(path, check_data_crc=check, chunk_bytes=chunk)
                assert got == SMALL[:complete], cut
                if between_records:
                    assert err is None, cut
                else:
                    assert err is not None and err.offset == starts[complete], cut
        if between_records:
            assert count_records(path) == complete, cut
        else:
            with pytest.raises(TFRecordError) as info:
                count_records(path)
            assert info.value.offset == starts[complete], cut


@pytest.mark.parametrize("check", [True, False])
def test_file_shrinking_during_iteration_raises(tmp_path, check):
    records = [bytes([i]) * 100 for i in range(3)]
    path = tmp_path / "shrinks.tfrecord"
    path.write_bytes(encode(records))
    starts = record_starts(records)
    # at most 16 bytes are buffered ahead of the record being returned
    it = iter_records(path, check_data_crc=check, chunk_bytes=16)
    assert next(it) == records[0]
    os.truncate(path, starts[1] + 40)
    with pytest.raises(TFRecordError) as info:
        next(it)
    assert info.value.offset == starts[1]


# ---- count_records -----------------------------------------------------------------------------------------
def test_count_records_agrees_with_iteration(tmp_path):
    rng = np.random.default_rng(5)
    path = tmp_path / "count.tfrecord"
    for n in (0, 1, 2, 17, 300):
        records = random_records(rng, n, 9000)  # payloads both smaller and larger than the 4 to 8 KiB read buffer
        path.write_bytes(encode(records))
        assert count_records(path) == n
        assert sum(1 for _ in iter_records(path)) == n
        assert sum(1 for _ in iter_records(path, check_data_crc=False, chunk_bytes=50)) == n


# ---- errors ------------------------------------------------------------------------------------------------
def test_error_carries_path_and_offset_and_survives_pickling(tmp_path):
    path = tmp_path / "bad.tfrecord"
    blob = bytearray(encode([b"first", b"second"]))
    blob[-1] ^= 0xFF  # payload CRC of record 1, which starts at byte 16 + 5 = 21
    path.write_bytes(blob)
    with pytest.raises(TFRecordError) as info:
        list(iter_records(path))
    err = info.value
    assert err.path == str(path)
    assert err.offset == 21
    assert "record 1" in err.reason
    assert str(path) in str(err) and "byte offset 21" in str(err)

    clone = pickle.loads(pickle.dumps(err))  # as when it is raised in a worker process
    assert type(clone) is TFRecordError
    assert (clone.path, clone.offset, clone.reason, str(clone)) == (err.path, err.offset, err.reason, str(err))


def test_bad_arguments(tmp_path):
    missing = tmp_path / "missing.tfrecord"
    with pytest.raises(FileNotFoundError):
        list(iter_records(missing))
    with pytest.raises(FileNotFoundError):
        count_records(missing)

    path = tmp_path / "ok.tfrecord"
    path.write_bytes(encode([b"x"]))
    for chunk in (0, -1):
        with pytest.raises(ValueError, match="chunk_bytes"):
            list(iter_records(path, chunk_bytes=chunk))

    if os.path.exists("/dev/null"):  # a file whose size is not known in advance is refused, not read as empty
        with pytest.raises(ValueError, match="regular file"):
            list(iter_records("/dev/null"))
        with pytest.raises(ValueError, match="regular file"):
            count_records("/dev/null")


# ---- writer ------------------------------------------------------------------------------------------------
def test_write_goes_through_a_temporary_file_in_the_same_directory(tmp_path):
    path = tmp_path / "shard.tfrecord"
    old = encode([b"old"])
    path.write_bytes(old)
    seen: list[list[str]] = []

    def records():
        yield b"new" * 100_000  # larger than the writer's buffer, so bytes have reached the temporary file
        seen.append(sorted(os.listdir(tmp_path)))
        assert path.read_bytes() == old  # the destination is untouched while the write is under way
        yield b""

    assert write_records(path, records()) == 2
    assert len(seen) == 1 and len(seen[0]) == 2
    temporary = next(name for name in seen[0] if name != "shard.tfrecord")
    assert temporary.startswith(".shard.tfrecord.") and temporary.endswith(".tmp")
    assert os.listdir(tmp_path) == ["shard.tfrecord"]  # the temporary file is gone
    assert list(iter_records(path)) == [b"new" * 100_000, b""]


@pytest.mark.parametrize("existing", [True, False])
def test_failed_write_leaves_no_trace(tmp_path, existing):
    path = tmp_path / "shard.tfrecord"
    old = encode([b"old"])
    if existing:
        path.write_bytes(old)

    def records():
        yield b"new" * 100_000
        raise RuntimeError("generator failed")

    with pytest.raises(RuntimeError, match="generator failed"):
        write_records(path, records())
    if existing:
        assert os.listdir(tmp_path) == ["shard.tfrecord"]
        assert path.read_bytes() == old
    else:
        assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("bad", ["text", bytearray(b"abc"), memoryview(b"abc"), np.zeros(3, np.float64), 7, None])
def test_write_rejects_records_that_are_not_bytes(tmp_path, bad):
    path = tmp_path / "shard.tfrecord"
    with pytest.raises(TypeError, match="record 1"):
        write_records(path, [b"fine", bad])
    assert os.listdir(tmp_path) == []


def test_write_in_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert write_records("bare-name.tfrecord", [b"a", b"b"]) == 2  # a path without a directory part
    assert os.listdir(tmp_path) == ["bare-name.tfrecord"]
    assert list(iter_records("bare-name.tfrecord")) == [b"a", b"b"]


def test_write_into_missing_directory_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        write_records(tmp_path / "no-such-dir" / "shard.tfrecord", [b"a"])
    assert os.listdir(tmp_path) == []


# ---- I/O pattern and memory --------------------------------------------------------------------------------
class SpyFileIO(io.FileIO):
    """Raw file that logs (file position, bytes requested, bytes returned) for every read."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reads: list[tuple[int, int, int]] = []

    def readinto(self, buffer):
        position = self.tell()
        n = super().readinto(buffer)
        self.reads.append((position, len(buffer), n))
        return n


@pytest.fixture
def raw_files(monkeypatch):
    """Make womdcut.tfrecord open its files through SpyFileIO; returns the list of files opened so far."""
    opened: list[SpyFileIO] = []

    def spy_open(file, mode, buffering):
        assert mode == "rb" and buffering == 0
        opened.append(SpyFileIO(file, "rb"))
        return opened[-1]

    monkeypatch.setattr(tfrecord, "open", spy_open, raising=False)
    return opened


def test_reads_are_sequential_and_chunked(tmp_path, raw_files):
    chunk = 4096
    rng = np.random.default_rng(6)
    path = tmp_path / "seq.tfrecord"

    # records smaller than a chunk: the file is read as consecutive chunks, each exactly once
    records = [rng.bytes(int(n)) for n in rng.integers(0, 600, 300)]
    path.write_bytes(encode(records))
    size = path.stat().st_size
    assert size > 20 * chunk
    assert list(iter_records(path, chunk_bytes=chunk)) == records
    reads = raw_files[-1].reads
    assert [position for position, _, _ in reads] == list(range(0, size, chunk))
    assert all(asked == chunk for _, asked, _ in reads)
    assert sum(n for _, _, n in reads) == size

    # with records larger than a chunk too: still strictly front to back, every byte read once
    records = [rng.bytes(int(n)) for n in rng.integers(0, 20_000, 40)]
    path.write_bytes(encode(records))
    size = path.stat().st_size
    assert list(iter_records(path, chunk_bytes=chunk)) == records
    reads = raw_files[-1].reads
    position = 0
    for at, asked, n in reads:
        assert at == position and 0 < n <= asked
        assert asked % chunk == 0 and asked <= 20_000  # whole chunks; more than one only inside a large record
        position += n
    assert position == size
    assert len(reads) <= size // chunk + 1


def test_file_is_closed_after_use(tmp_path, raw_files):
    path = tmp_path / "close.tfrecord"
    blob = encode(SMALL)
    path.write_bytes(blob)

    assert list(iter_records(path, chunk_bytes=8)) == SMALL  # read to the end
    assert raw_files[-1].closed

    it = iter_records(path, chunk_bytes=8)  # abandoned after the first record
    assert next(it) == SMALL[0]
    assert not raw_files[-1].closed
    it.close()
    assert raw_files[-1].closed

    path.write_bytes(blob[:-1])  # ends with an error
    with pytest.raises(TFRecordError):
        list(iter_records(path, chunk_bytes=8))
    assert raw_files[-1].closed
    assert len(raw_files) == 3


def traced_peak(run) -> int:
    """Peak number of bytes allocated while run() executes, relative to what was allocated before."""
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        run()
        return tracemalloc.get_traced_memory()[1] - before
    finally:
        if not already_tracing:
            tracemalloc.stop()


def test_memory_stays_near_one_chunk_plus_one_record(tmp_path):
    path = tmp_path / "mem.tfrecord"
    slack = 32_000  # interpreter objects created along the way

    # many records, each smaller than a chunk: 3 MB file, 64 KiB chunks
    record_bytes, n, chunk = 20_000, 150, 1 << 16
    path.write_bytes(encode([bytes([i]) * record_bytes for i in range(n)]))
    assert path.stat().st_size > 40 * chunk

    def read_all():
        assert sum(len(payload) for payload in iter_records(path, chunk_bytes=chunk)) == n * record_bytes

    # the loop variable still holds the previous record while the next one is being read: two records
    assert traced_peak(read_all) < chunk + 2 * record_bytes + slack

    # one record much larger than a chunk: it is built in place, not assembled from pieces
    record_bytes, chunk = 1 << 20, 4096
    path.write_bytes(encode([os.urandom(record_bytes)]))

    def read_big():
        (payload,) = iter_records(path, chunk_bytes=chunk)
        assert len(payload) == record_bytes

    assert traced_peak(read_big) < chunk + record_bytes + slack


# ---- property tests ----------------------------------------------------------------------------------------
payload_lists = st.lists(st.binary(max_size=200), max_size=12)
nonempty_payload_lists = st.lists(st.binary(max_size=120), min_size=1, max_size=8)
chunk_sizes = st.integers(min_value=1, max_value=96)


@HYP
@given(records=payload_lists, chunk=chunk_sizes, check=st.booleans())
def test_property_round_trip(tmp_path, records, chunk, check):
    path = tmp_path / "prop.tfrecord"
    assert write_records(path, records) == len(records)
    assert path.read_bytes() == encode(records)
    assert list(iter_records(path, check_data_crc=check, chunk_bytes=chunk)) == records
    assert count_records(path) == len(records)


@HYP
@given(records=nonempty_payload_lists, chunk=chunk_sizes, check=st.booleans(), data=st.data())
def test_property_truncation_never_passes_silently(tmp_path, records, chunk, check, data):
    blob = encode(records)
    starts = record_starts(records)
    cut = data.draw(st.integers(0, len(blob) - 1), label="cut")
    path = tmp_path / "prop.tfrecord"
    path.write_bytes(blob[:cut])
    complete = sum(end <= cut for end in starts[1:])

    got, err = read_until_error(path, check_data_crc=check, chunk_bytes=chunk)
    assert got == records[:complete]
    if cut in starts:  # the cut removed whole records only: indistinguishable from a shorter file
        assert err is None
        assert count_records(path) == complete
    else:
        assert err is not None and err.offset == starts[complete]
        with pytest.raises(TFRecordError):
            count_records(path)


@HYP
@given(records=nonempty_payload_lists, chunk=chunk_sizes, data=st.data())
def test_property_any_bit_flip_is_detected_when_crcs_are_checked(tmp_path, records, chunk, data):
    blob = bytearray(encode(records))
    pos = data.draw(st.integers(0, len(blob) - 1), label="byte")
    blob[pos] ^= 1 << data.draw(st.integers(0, 7), label="bit")
    path = tmp_path / "prop.tfrecord"
    path.write_bytes(blob)
    k, _part = byte_regions(records)[pos]

    got, err = read_until_error(path, chunk_bytes=chunk)
    assert got == records[:k]
    assert err is not None and err.offset == record_starts(records)[k]


# ---- opt-in: throughput and real data ----------------------------------------------------------------------
@pytest.mark.skipif(os.environ.get("RUN_BENCH") != "1", reason="throughput measurement: set RUN_BENCH=1, run with -s")
def test_throughput_64_mib(tmp_path):
    """Write 64 records of 1 MiB (random bytes generated in memory) and time reading them back. The file has just
    been written, so it is read from the page cache: this measures the code, not the disk. MiB = 2**20 bytes."""
    rng = np.random.default_rng(0)
    records = [rng.bytes(1 << 20) for _ in range(64)]
    path = tmp_path / "bench.tfrecord"
    try:
        t0 = time.perf_counter()
        assert write_records(path, records) == 64
        t_write = time.perf_counter() - t0
        mib = path.stat().st_size / (1 << 20)

        def best_of(repeats, run):
            times = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                run()
                times.append(time.perf_counter() - t0)
            return min(times), sorted(times)[len(times) // 2]

        def read(check):
            assert sum(len(payload) for payload in iter_records(path, check_data_crc=check)) == 64 << 20

        lines = [f"file {mib:.2f} MiB, 64 records of 1 MiB",
                 f"write_records (with fsync)       {mib / t_write:8.0f} MiB/s"]
        for label, run in [("iter_records, payload CRC on ", lambda: read(True)),
                           ("iter_records, payload CRC off", lambda: read(False)),
                           ("count_records                ", lambda: count_records(path))]:
            best, median = best_of(5, run)
            lines.append(f"{label}    {mib / best:8.0f} MiB/s best of 5, {mib / median:8.0f} MiB/s median")
        print("\n" + "\n".join(lines))
    finally:
        path.unlink(missing_ok=True)


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="needs a real WOMD shard on disk (set RUN_SLOW=1)")
def test_real_shard():
    from waymo_open_dataset.protos import scenario_pb2

    from womdcut import paths

    candidates = (paths.raw_shard(split, i) for split, (_, n) in paths.SPLITS.items() for i in range(min(n, 5)))
    shard = next((p for p in candidates if p.is_file()), None)
    if shard is None:
        pytest.skip("no raw shard on disk")

    sizes = [len(payload) for payload in iter_records(shard)]  # every length CRC and payload CRC is verified
    assert len(sizes) > 0
    assert sum(sizes) + 16 * len(sizes) == shard.stat().st_size
    assert count_records(shard) == len(sizes)

    it = iter_records(shard, check_data_crc=False)
    scenario = scenario_pb2.Scenario.FromString(next(it))
    it.close()
    assert scenario.scenario_id and len(scenario.tracks) > 0 and len(scenario.timestamps_seconds) > 0
