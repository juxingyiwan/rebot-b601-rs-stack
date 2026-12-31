#!/usr/bin/env bash
# =============================================================================
#  B601-RS x Evo-RLT — Single Configuration Entry (Template)
#  Usage: source ./config.sh
#  Every variable uses ${VAR:-default} so callers may override via env.
# =============================================================================

_B601_SELF="$(readlink -f "${BASH_SOURCE[0]}")"
export B601_ROOT="${B601_ROOT:-$(cd "$(dirname "$_B601_SELF")" && pwd)}"

# Upstream repository (cloned into native/, never edited directly)
export DEPS_DIR="${DEPS_DIR:-$B601_ROOT/native}"
export EVO_RLT_REPO="${EVO_RLT_REPO:-$DEPS_DIR/Evo-RLT}"
export EVO_RLT_UPSTREAM_URL="${EVO_RLT_UPSTREAM_URL:-https://github.com/MINT-SJTU/Evo-RLT.git}"
export EVO_RLT_UPSTREAM_COMMIT="${EVO_RLT_UPSTREAM_COMMIT:-43ae17afc9a4eeac9d844a3aeafa5950b6c67a9d}"

# Unified Python environment (Python 3.12 + conda-forge ffmpeg>=7,<8)
export CONDA_ROOT="${CONDA_ROOT:-$(conda info --base 2>/dev/null || true)}"
export ENV_NAME="${ENV_NAME:-evo-rlt}"
if [ -n "${CONDA_ROOT}" ] && [ -x "$CONDA_ROOT/envs/$ENV_NAME/bin/python" ]; then
  export PY_EVO_RLT="${PY_EVO_RLT:-$CONDA_ROOT/envs/$ENV_NAME/bin/python}"
else
  export PY_EVO_RLT="${PY_EVO_RLT:-$(command -v python3 || command -v python)}"
fi

# Hardware interfaces (dual-CAN SocketCAN @ 1 Mbps)
export CAN_FOLLOWER="${CAN_FOLLOWER:-can0}"
export CAN_LEADER="${CAN_LEADER:-can1}"
export CAM_FRONT_MATCH="${CAM_FRONT_MATCH:-<FRONT_CAMERA_MATCH>}"
export CAM_SIDE_MATCH="${CAM_SIDE_MATCH:-<SIDE_CAMERA_MATCH>}"

# External runtime paths (keep weights, datasets & outputs outside git)
export DATASET_ROOT="${DATASET_ROOT:-$B601_ROOT/datasets}"
export MODELS_ROOT="${MODELS_ROOT:-$B601_ROOT/models}"
export RUNS_DIR="${RUNS_DIR:-$B601_ROOT/runs}"
