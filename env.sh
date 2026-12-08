# Source this before running anything:
#   source /home/henry/Desktop/Drive/Waymo/env.sh
#
# Layout
#   WOMD_CODE       code repository (system SSD)
#   WOMD_FAST_ROOT  frequently-read derived data and the compact store (system SSD, capped, see womdcut/paths.py)
#   WOMD_DATA_ROOT  raw WOMD files and every large artefact (data disk)
export WOMD_CODE=${WOMD_CODE:-/home/henry/Desktop/Drive/Waymo}
export WOMD_DATA_ROOT=${WOMD_DATA_ROOT:-/data/backup/Waymo}
export WOMD_FAST_ROOT=${WOMD_FAST_ROOT:-$WOMD_CODE/fast}
# The compact store is read by every later stage, so it lives on the SSD (about 50 GB, approved 2026-12-07);
# the SSD budget of WOMD_FAST_ROOT is capped and a reserve of free space is kept (womdcut/paths.py).
export WOMD_STORE_ROOT=${WOMD_STORE_ROOT:-$WOMD_FAST_ROOT/store}
export WOMD_FAST_CAP_GB=${WOMD_FAST_CAP_GB:-120}
export WOMD_SSD_MIN_FREE_GB=${WOMD_SSD_MIN_FREE_GB:-200}

# Interpreter: a thin venv layered on the base conda env (torch, numpy, lightgbm ... come from base).
export WOMD_PY=$WOMD_CODE/.venv/bin/python
export PATH=$WOMD_CODE/.venv/bin:$HOME/google-cloud-sdk/bin:$PATH
# Waymo's compiled protos are installed with --no-deps into .venv/wod_protos (no TensorFlow).
export PYTHONPATH=$WOMD_CODE:$WOMD_CODE/.venv/wod_protos${PYTHONPATH:+:$PYTHONPATH}

# Large scratch space goes to the data disk; small caches stay on the SSD because the data disk is
# slow for many small files.
export WOMD_TMP=$WOMD_DATA_ROOT/tmp
export PIP_CACHE_DIR=$WOMD_DATA_ROOT/cache/pip
export TORCH_HOME=$WOMD_DATA_ROOT/cache/torch
export HF_HOME=$WOMD_DATA_ROOT/cache/hf
export NUMBA_CACHE_DIR=$WOMD_FAST_ROOT/cache/numba
export MPLCONFIGDIR=$WOMD_FAST_ROOT/cache/mpl

# One thread per worker process; scripts that want more set it themselves.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export PYTHONUNBUFFERED=1

mkdir -p "$WOMD_FAST_ROOT/cache/numba" "$WOMD_FAST_ROOT/cache/mpl" 2>/dev/null
