"""Stage 01: download WOMD shards (resumable).

    python scripts/s01_download.py --list     # remote sizes and shard names
    python scripts/s01_download.py --pilot    # 20 + 10 + 10 shards, about 9 GB
    python scripts/s01_download.py --all      # training_20s, validation, first 100 shards of training
"""
from womdcut.download import main

if __name__ == "__main__":
    raise SystemExit(main())
