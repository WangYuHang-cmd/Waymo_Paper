"""Stage 00: verify the environment before any data work.

    source env.sh && python scripts/s00_env_check.py
"""
from __future__ import annotations

import importlib
import os
import shutil
import sys

from womdcut import paths


def main() -> int:
    ok = True
    print(f"python          {sys.version.split()[0]}  ({sys.executable})")

    from google.protobuf.internal import api_implementation
    import google.protobuf as pb

    backend = api_implementation.Type()
    print(f"protobuf        {pb.__version__}  backend={backend}")
    if backend != "upb":
        print("  !! protobuf is not using the fast upb backend; parsing would be ~50x slower")
        ok = False

    from waymo_open_dataset.protos import map_pb2, scenario_pb2  # noqa: F401

    print(f"waymo protos    ok (tensorflow loaded: {'tensorflow' in sys.modules})")
    if "tensorflow" in sys.modules:
        ok = False

    for m in ["numpy", "scipy", "pandas", "pyarrow", "polars", "duckdb", "numba", "google_crc32c", "statsmodels",
              "sklearn", "lightgbm", "lifelines", "shapely", "torch", "matplotlib"]:
        try:
            mod = importlib.import_module(m)
            print(f"{m:15s} {getattr(mod, '__version__', '?')}")
        except Exception as e:  # pragma: no cover - diagnostic output
            print(f"{m:15s} MISSING ({type(e).__name__}: {e})")
            ok = False

    import google_crc32c

    print(f"crc32c impl     {google_crc32c.implementation}")

    try:
        import torch

        print(f"cuda            available={torch.cuda.is_available()}"
              + (f"  device={torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
    except Exception as e:  # pragma: no cover
        print(f"cuda            check failed: {e}")

    for name, p in [("code", paths.CODE), ("data root", paths.DATA), ("fast root", paths.FAST)]:
        exists = p.exists()
        free = shutil.disk_usage(p).free / 1e9 if exists else float("nan")
        print(f"{name:15s} {p}  exists={exists}  free={free:.0f} GB  writable={os.access(p, os.W_OK) if exists else False}")
        ok &= exists
    print(f"fast dir used   {paths.dir_size_gb(paths.FAST):.2f} GB of {paths.FAST_CAP_GB:.0f} GB cap; "
          f"may write more: {paths.fast_ok()}")

    gcloud = shutil.which("gcloud")
    print(f"gcloud          {gcloud}")
    print("RESULT:", "OK" if ok else "PROBLEMS FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
