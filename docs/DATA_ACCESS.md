# Getting the data

The Waymo Open Motion Dataset cannot be downloaded anonymously. You need a Google account that has
accepted the licence at <https://waymo.com/open>, and the Google Cloud CLI.

## 1. Install the Google Cloud CLI (no sudo)

Put it on a fast local disk: the SDK is ~36,000 small files and is very slow on a busy HDD.

```bash
curl -O https://dl.google.com/dl/cloudsdk/channels/rapid/downloads/google-cloud-cli-linux-x86_64.tar.gz
tar -xf google-cloud-cli-linux-x86_64.tar.gz -C ~/
export PATH=$HOME/google-cloud-sdk/bin:$PATH
gcloud --version
```

## 2. Log in

```bash
gcloud auth login        # opens a browser; use the account that accepted the licence
gcloud storage ls gs://waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario/
```

A 403 on the listing means the account has not accepted the licence.

## 3. Download

`scripts/s01_download.py` does this with resumable `gcloud storage rsync`, at low I/O priority, and
writes a manifest of remote sizes and CRC32C checksums. The splits used here:

| Split | Shards | Use |
|---|---|---|
| `training_20s` | 1000 | Primary source: non-overlapping 20 s segments |
| `validation` | 150 | Held-out replication (9.1 s windows from different segments) |
| `training` | first 100 | The 9.1 s format used by the conference paper |

```bash
source env.sh
python scripts/s01_download.py --pilot       # 20 + 10 + 10 shards, about 9 GB
python scripts/s01_download.py --all         # the rest
python scripts/s02_verify_raw.py             # sizes and CRC32C against the remote manifest
```

Files land in `$WOMD_DATA_ROOT/raw/womd_v1_3_1/scenario/<split>/`.
