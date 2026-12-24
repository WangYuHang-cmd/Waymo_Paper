"""Stage 59: fetch single nuPlan log databases out of the split zips without downloading the zips (HTTP ranges).

    python scripts/s59_nuplan_fetch.py --split val --out DIR [--logs NAME,...] [--limit N] [--list]

The v1.1 zips on Motional's anonymous S3 bucket hold one SQLite database per log. The zip's central directory is read
once by range requests and cached as JSON next to the output (zipdir_<split>.json: name, compression method, sizes, CRC
and local header offset of every member); each requested member is then fetched by a range request, inflated, checked
against its CRC-32 and uncompressed size, and written atomically to DIR/<log>.db. Existing files of the right size are
skipped, so an interrupted run resumes. The caller deletes databases after ingesting them (the largest is 3.0 GB).
Terms: CC BY-NC-SA 4.0 and Motional's Dataset Terms, accepted by an author on 2026-12-21; non-commercial use only.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import time
import zlib
from pathlib import Path

import requests

BUCKET = "https://motional-nuplan.s3.ap-northeast-1.amazonaws.com/public/nuplan-v1.1"
ZIPS = {"mini": "nuplan-v1.1_mini.zip", "val": "nuplan-v1.1_val.zip", "test": "nuplan-v1.1_test.zip",
        "train_boston": "nuplan-v1.1_train_boston.zip"}
EOCD, EOCD64, LOCATOR64 = b"PK\x05\x06", b"PK\x06\x06", b"PK\x06\x07"
CHUNK = 1 << 20
TRIES = 8


def _get(url: str, first: int, last: int, stream: bool = False) -> requests.Response:
    """Bytes first..last (inclusive) of url; retries with growing pauses."""
    for attempt in range(TRIES):
        try:
            r = requests.get(url, headers={"Range": f"bytes={first}-{last}"}, stream=stream, timeout=120)
            if r.status_code == 206:
                return r
            raise RuntimeError(f"HTTP {r.status_code}")
        except (requests.RequestException, RuntimeError) as exc:
            if attempt == TRIES - 1:
                raise RuntimeError(f"{url} bytes {first}-{last}: {exc}") from exc
            time.sleep(min(300, 5 * 2 ** attempt))
    raise AssertionError


def zip_directory(url: str) -> list[dict]:
    """The members of the zip at url: name, method, crc, csize, usize, offset (of the local header), from its central
    directory (zip64 supported)."""
    size = int(requests.head(url, timeout=60, allow_redirects=True).headers["Content-Length"])
    tail = _get(url, max(0, size - 70_000), size - 1).content
    at = tail.rfind(EOCD)
    if at < 0:
        raise ValueError(f"{url}: no end-of-central-directory record")
    n, cd_size, cd_offset = struct.unpack("<HII", tail[at + 10:at + 20])
    loc = tail.rfind(LOCATOR64, 0, at)
    if loc >= 0:
        eocd64 = struct.unpack("<Q", tail[loc + 8:loc + 16])[0]
        head = _get(url, eocd64, eocd64 + 55).content
        if head[:4] != EOCD64:
            raise ValueError(f"{url}: broken zip64 record")
        n, cd_size, cd_offset = struct.unpack("<QQQ", head[32:56])
    cd = _get(url, cd_offset, cd_offset + cd_size - 1).content
    out, pos = [], 0
    for _ in range(n):
        if cd[pos:pos + 4] != b"PK\x01\x02":
            raise ValueError(f"{url}: broken central directory at entry {len(out)}")
        method, crc, csize, usize = struct.unpack("<HxxxxIII", cd[pos + 10:pos + 28])
        n_name, n_extra, n_comment = struct.unpack("<HHH", cd[pos + 28:pos + 34])
        offset = struct.unpack("<I", cd[pos + 42:pos + 46])[0]
        name = cd[pos + 46:pos + 46 + n_name].decode("utf-8")
        extra = cd[pos + 46 + n_name:pos + 46 + n_name + n_extra]
        if 0xFFFFFFFF in (csize, usize, offset):          # zip64 extra field: usize, csize, offset in this order
            k = 0
            while k + 4 <= len(extra):
                tag, length = struct.unpack("<HH", extra[k:k + 4])
                if tag == 1:
                    vals = struct.unpack(f"<{length // 8}Q", extra[k + 4:k + 4 + 8 * (length // 8)])
                    it = iter(vals)
                    usize = next(it) if usize == 0xFFFFFFFF else usize
                    csize = next(it) if csize == 0xFFFFFFFF else csize
                    offset = next(it) if offset == 0xFFFFFFFF else offset
                    break
                k += 4 + length
        out.append({"name": name, "method": method, "crc": crc, "csize": csize, "usize": usize, "offset": offset})
        pos += 46 + n_name + n_extra + n_comment
    return out


def fetch(url: str, m: dict, dest: Path) -> None:
    """Fetch one member to dest (atomically), inflating it and checking its size and CRC-32."""
    head = _get(url, m["offset"], m["offset"] + 29).content
    if head[:4] != b"PK\x03\x04":
        raise ValueError(f"{m['name']}: no local header at {m['offset']}")
    n_name, n_extra = struct.unpack("<HH", head[26:30])
    start = m["offset"] + 30 + n_name + n_extra
    inflate = zlib.decompressobj(-15) if m["method"] == 8 else None
    if m["method"] not in (0, 8):
        raise ValueError(f"{m['name']}: compression method {m['method']}")
    crc, size, tmp = 0, 0, dest.with_suffix(".part")
    with open(tmp, "wb") as fh, _get(url, start, start + m["csize"] - 1, stream=True) as r:
        for block in r.iter_content(CHUNK):
            data = inflate.decompress(block) if inflate else block
            crc, size = zlib.crc32(data, crc), size + len(data)
            fh.write(data)
        if inflate:
            data = inflate.flush()
            crc, size = zlib.crc32(data, crc), size + len(data)
            fh.write(data)
    if size != m["usize"] or crc != m["crc"]:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"{m['name']}: size {size} (expected {m['usize']}), crc {crc:08x} (expected {m['crc']:08x})")
    os.replace(tmp, dest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", required=True, choices=sorted(ZIPS))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--logs", default="", help="comma-separated log names (default: all)")
    ap.add_argument("--limit", type=int, default=0, help="at most this many databases (0: all)")
    ap.add_argument("--list", action="store_true", help="print the members and stop")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    url, listing = f"{BUCKET}/{ZIPS[a.split]}", a.out / f"zipdir_{a.split}.json"
    if listing.exists():
        members = json.loads(listing.read_text())
    else:
        members = zip_directory(url)
        listing.write_text(json.dumps(members))
    dbs = [m for m in members if m["name"].endswith(".db")]
    wanted = {x.strip() for x in a.logs.split(",") if x.strip()}
    if wanted:
        dbs = [m for m in dbs if Path(m["name"]).stem in wanted]
        if missing := wanted - {Path(m["name"]).stem for m in dbs}:
            raise SystemExit(f"not in the {a.split} zip: {sorted(missing)}")
    if a.list:
        print(json.dumps([{"log": Path(m["name"]).stem, "gb": round(m["usize"] / 1e9, 3)} for m in dbs], indent=1))
        return 0
    done = 0
    for m in dbs:
        dest = a.out / f"{Path(m['name']).stem}.db"
        if dest.exists() and dest.stat().st_size == m["usize"]:
            continue
        t0 = time.perf_counter()
        fetch(url, m, dest)
        done += 1
        print(f"{dest.name} {m['usize'] / 1e9:.2f} GB in {time.perf_counter() - t0:.0f} s", flush=True)
        if a.limit and done >= a.limit:
            break
    print(f"FETCH_DONE {a.split}: {done} new databases in {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
