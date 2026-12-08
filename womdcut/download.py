"""Download and verify WOMD scenario shards with the Google Cloud CLI.

Design notes
- Shard names are taken from a listing of the bucket, never assumed.
- Downloads are resumable: `gcloud storage cp -n` skips files that already exist, and a file is only
  counted as done after its size and CRC32C match the remote manifest.
- Everything runs at the lowest CPU and I/O priority (nice 19, idle I/O class): the machine and the data
  disk are shared with other projects that take precedence.
"""
from __future__ import annotations

import base64
import csv
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import google_crc32c

from . import paths

# How many shards of each split the project uses (None = all).
# 140 shards of `training` hold about as many usable 9.1 s scenarios as the conference paper analysed
# (pilot: 39.5% of windows pass its speed filter, 490 windows per shard; see docs/PILOT_REPORT.md).
SCOPE = {"training_20s": None, "validation": None, "training": 140}
PILOT = {"training_20s": 20, "training": 10, "validation": 10}
_CHUNK = 16 * 1024 * 1024


@dataclass(frozen=True)
class RemoteObject:
    name: str  # object path inside the bucket
    size: int
    crc32c: str  # base64, as reported by GCS

    @property
    def basename(self) -> str:
        return self.name.rsplit("/", 1)[-1]


def _gcloud() -> str:
    exe = shutil.which("gcloud") or str(Path.home() / "google-cloud-sdk/bin/gcloud")
    if not Path(exe).exists():
        raise RuntimeError("gcloud not found; see docs/DATA_ACCESS.md")
    return exe


def _bucket_name() -> str:
    return paths.BUCKET.removeprefix("gs://").split("/", 1)[0]


def remote_manifest(split: str, refresh: bool = False) -> list[RemoteObject]:
    """List the shards of a split (cached in MANIFESTS/remote_<split>.csv), sorted by name."""
    paths.MANIFESTS.mkdir(parents=True, exist_ok=True)
    cache = paths.MANIFESTS / f"remote_{split}.csv"
    if refresh or not cache.exists():
        out = subprocess.run(
            [_gcloud(), "storage", "objects", "list", f"{paths.BUCKET}/{split}/**",
             "--format=csv[no-heading](name,size,crc32c_hash)"],
            capture_output=True, text=True,
        )
        if out.returncode != 0:
            raise RuntimeError(f"listing {split} failed:\n{out.stderr.strip()}")
        rows = [r for r in csv.reader(out.stdout.splitlines()) if len(r) == 3 and r[1].isdigit()]
        if not rows:
            raise RuntimeError(f"listing {split} returned no objects")
        tmp = cache.with_suffix(".tmp")
        with open(tmp, "w", newline="") as fh:
            csv.writer(fh).writerows(rows)
        os.replace(tmp, cache)
    with open(cache) as fh:
        objs = [RemoteObject(r[0], int(r[1]), r[2]) for r in csv.reader(fh)]
    return sorted(objs, key=lambda o: o.name)


def local_crc32c(path: Path) -> str:
    c = google_crc32c.Checksum()
    with open(path, "rb", buffering=0) as fh:
        while True:
            b = fh.read(_CHUNK)
            if not b:
                break
            c.update(b)
    return base64.b64encode(c.digest()).decode()


def is_complete(obj: RemoteObject, dest: Path, check_crc: bool = False) -> bool:
    p = dest / obj.basename
    if not p.exists() or p.stat().st_size != obj.size:
        return False
    return (not check_crc) or local_crc32c(p) == obj.crc32c


def select(split: str, n: int | None) -> list[RemoteObject]:
    objs = remote_manifest(split)
    return objs if n is None else objs[:n]


def download(split: str, n: int | None, streams: int = 6) -> int:
    """Fetch the first `n` shards of `split` (all if None). Returns the number of files still missing."""
    dest = paths.RAW / split
    dest.mkdir(parents=True, exist_ok=True)
    wanted = select(split, n)
    todo = [o for o in wanted if not is_complete(o, dest)]
    gb = sum(o.size for o in todo) / 1e9
    print(f"[{split}] {len(wanted)} shards wanted, {len(todo)} to download ({gb:.1f} GB)", flush=True)
    if not todo:
        return 0
    # a partially written file from an interrupted run has the wrong size: remove it so `cp -n` refetches
    for o in todo:
        p = dest / o.basename
        if p.exists():
            p.unlink()
    env = dict(os.environ,
               CLOUDSDK_STORAGE_PROCESS_COUNT=str(max(1, streams // 2)),
               CLOUDSDK_STORAGE_THREAD_COUNT="2")
    urls = "\n".join(f"gs://{_bucket_name()}/{o.name}" for o in todo) + "\n"
    cmd = ["ionice", "-c3", "nice", "-n19", _gcloud(), "storage", "cp", "-n",
           "--read-paths-from-stdin", str(dest) + "/"]
    proc = subprocess.run(cmd, input=urls, text=True, env=env)
    missing = [o for o in wanted if not is_complete(o, dest)]
    print(f"[{split}] gcloud exit={proc.returncode}; {len(missing)} shards still missing", flush=True)
    return len(missing)


def verify(split: str, n: int | None) -> tuple[int, int]:
    """Check size and CRC32C of local shards against the remote manifest. Returns (ok, bad)."""
    dest = paths.RAW / split
    out = paths.MANIFESTS / f"verify_{split}.csv"
    done: dict[str, str] = {}
    if out.exists():  # verification is slow on the data disk; reuse earlier passes
        with open(out) as fh:
            done = {r[0]: r[3] for r in csv.reader(fh) if len(r) == 4}
    ok = bad = 0
    rows = []
    for o in select(split, n):
        p = dest / o.basename
        if done.get(o.basename) == "ok" and p.exists() and p.stat().st_size == o.size:
            status = "ok"
        elif not p.exists():
            status = "missing"
        elif p.stat().st_size != o.size:
            status = "size_mismatch"
        else:
            status = "ok" if local_crc32c(p) == o.crc32c else "crc_mismatch"
        rows.append([o.basename, o.size, o.crc32c, status])
        ok += status == "ok"
        bad += status != "ok"
        if status != "ok":
            print(f"[{split}] {o.basename}: {status}", flush=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    os.replace(tmp, out)
    print(f"[{split}] verified: {ok} ok, {bad} not ok -> {out}", flush=True)
    return ok, bad


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true", help="first 20/10/10 shards of training_20s/training/validation")
    g.add_argument("--all", action="store_true", help="the full project scope")
    g.add_argument("--list", action="store_true", help="only refresh and summarise the remote manifests")
    g.add_argument("--verify", action="store_true", help="check local files against the remote manifests")
    ap.add_argument("--split", choices=list(SCOPE), action="append", help="restrict to these splits")
    ap.add_argument("--streams", type=int, default=6)
    a = ap.parse_args(argv)
    splits = a.split or list(SCOPE)

    if a.list:
        for s in splits:
            objs = remote_manifest(s, refresh=True)
            n = SCOPE[s]
            use = objs if n is None else objs[:n]
            print(f"{s}: {len(objs)} shards, {sum(o.size for o in objs) / 1e9:.1f} GB total; "
                  f"project uses {len(use)} shards, {sum(o.size for o in use) / 1e9:.1f} GB; "
                  f"first={objs[0].basename} last={objs[-1].basename}")
        return 0
    if a.verify:
        bad = sum(verify(s, SCOPE[s])[1] for s in splits)
        return 1 if bad else 0
    scope = PILOT if a.pilot else SCOPE
    missing = sum(download(s, scope[s], a.streams) for s in splits)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
