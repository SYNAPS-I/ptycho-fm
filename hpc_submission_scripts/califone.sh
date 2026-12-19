#!/usr/bin/env bash
# Run this inside an interactive PBS/qsub session, for example:
#   qsub -I -q AiLowQ -l mem=400mb,ncpus=1,ngpus=1,gdata=true
#
# The script flattens the nested Ptychodus data layout using symlinks and
# starts training. Set RAW_BASE and optionally CONFIG_PATH or FLAT_DIR.

# WARNING: Not tested with the current status of Califone

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONFIG_PATH="${CONFIG_PATH:-$PROJECT_DIR/config.yaml}"

# This is the parent that contains S03000-03999. create_symlinks.sh scans
# "$RAW_BASE"/S*-*/Sxxxxx for ptychodus_dp.hdf5 and ptychodus_para.hdf5.
RAW_BASE="${RAW_BASE:?Set RAW_BASE to the directory containing the nested scans}"

# Directory used by training. It will contain Sxxxxx_dp.hdf5 and
# Sxxxxx_para.hdf5 symlinks.
FLAT_DIR="${FLAT_DIR:-workspace/flat_data}"
NORMALIZATION_PATH="${NORMALIZATION_PATH:-}"

# File names inside each nested scan directory.
export DP_NAME="${DP_NAME:-ptychodus_dp.hdf5}"
export PARA_NAME="${PARA_NAME:-ptychodus_para.hdf5}"

# Set to 0 if your interactive environment already has the right Python stack.
LOAD_MODULES="${LOAD_MODULES:-1}"

# Repository virtual environment. Set VENV_PATH to override, or
# REQUIRE_VENV=0 to fall back to whatever python is on PATH.
VENV_PATH="${VENV_PATH:-$PROJECT_DIR/.venv}"
REQUIRE_VENV="${REQUIRE_VENV:-1}"

# Set to 0 to use the data and normalization paths in CONFIG_PATH.
UPDATE_CONFIG="${UPDATE_CONFIG:-1}"

# Training launch settings. Keep this in sync with the GPU count requested from
# qsub, for example ngpus=4 with NPROC_PER_NODE=4.
NNODES="${NNODES:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"

cd "$PROJECT_DIR"

if [[ -z "${PBS_JOBID:-}" ]]; then
  echo "WARNING: PBS_JOBID is not set. This script is intended to run inside qsub -I."
fi

if [[ "$LOAD_MODULES" == "1" ]] && command -v module >/dev/null 2>&1; then
  module load pytorch/2.6.0
fi

if [[ -f "$VENV_PATH/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source "$VENV_PATH/bin/activate"
elif [[ "$REQUIRE_VENV" == "1" ]]; then
  echo "ERROR: Repository venv not found at $VENV_PATH"
  echo "Set VENV_PATH to your virtual environment or REQUIRE_VENV=0 to use python from PATH."
  exit 1
else
  echo "WARNING: Repository venv not found at $VENV_PATH; using python from PATH."
fi

echo "Project: $PROJECT_DIR"
echo "Config:  $CONFIG_PATH"
echo "Source:  $RAW_BASE"
echo "Flat:    $FLAT_DIR"
echo "Python:  $(command -v python)"
echo

bash "$PROJECT_DIR/scripts/create_symlinks.sh" "$RAW_BASE" "$FLAT_DIR"

if [[ "$UPDATE_CONFIG" == "1" ]]; then
  mkdir -p workspace
  local_config="$(mktemp workspace/califone-config.XXXXXX)"
  trap 'rm -f -- "$local_config"' EXIT
  python - "$CONFIG_PATH" "$FLAT_DIR" "$NORMALIZATION_PATH" >"$local_config" <<'PY'
import sys
from pathlib import Path

import yaml

config_path, data_path, normalization_path = sys.argv[1:]
if not normalization_path:
    candidate = Path(data_path) / "normalization.pkl"
    normalization_path = str(candidate) if candidate.is_file() else None

print(yaml.safe_dump({
    "extends": str(Path(config_path).resolve()),
    "data": {
        "data_path": data_path,
        "packed": False,
        "normalization_dict_path": normalization_path,
        "test_normalization": normalization_path,
    },
}))
PY
  CONFIG_PATH="$local_config"
fi

echo
echo "Starting training..."
python -m torch.distributed.run \
  --nnodes "$NNODES" \
  --nproc-per-node "$NPROC_PER_NODE" \
  -m ptycho_fm.train --config "$CONFIG_PATH"
