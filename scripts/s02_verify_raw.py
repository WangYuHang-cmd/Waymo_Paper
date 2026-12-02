"""Stage 02: verify downloaded shards (size and CRC32C) against the remote manifest.

    python scripts/s02_verify_raw.py [--split training_20s]
"""
import sys

from womdcut.download import main

if __name__ == "__main__":
    raise SystemExit(main(["--verify", *sys.argv[1:]]))
