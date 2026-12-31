#!/usr/bin/env bash
# =============================================================================
#  B601-RS x Cosmos Policy — Single Configuration Entry (Template)
#  Usage: source ./config.sh
#  Every variable uses ${VAR:-default} so callers may override via env.
# =============================================================================

_B601_SELF="$(readlink -f "${BASH_SOURCE[0]}")"
export B601_ROOT="${B601_ROOT:-$(cd "$(dirname "$_B601_SELF")" && pwd)}"

# Upstream repository (cloned into native/, never edited directly)
export DEPS_DIR="${DEPS_DIR:-$B601_ROOT/native}"
export COSMOS_REPO="${COSMOS_REPO:-$DEPS_DIR/cosmos-policy}"
export COSMOS_UPSTREAM_URL="${COSMOS_UPSTREAM_URL:-https://github.com/NVlabs/cosmos-policy.git}"
export COSMOS_UPSTREAM_COMMIT="${COSMOS_UPSTREAM_COMMIT:-18a2accadf4e7a3531e56754102af5a24d2316da}"

# Python environments (server training/inference vs hardware client)
export CONDA_ROOT="${CONDA_ROOT:-$(conda info --base 2>/dev/null || true)}"
export ENV_SERVER_NAME="${ENV_SERVER_NAME:-cosmos-policy}"
export ENV_CLIENT_NAME="${ENV_CLIENT_NAME:-b601_rs}"
if [ -n "${CONDA_ROOT}" ] && [ -x "$CONDA_ROOT/envs/$ENV_SERVER_NAME/bin/python" ]; then
  export PY_SERVER="${PY_SERVER:-$CONDA_ROOT/envs/$ENV_SERVER_NAME/bin/python}"
else
  export PY_SERVER="${PY_SERVER:-$(command -v python3 || command -v python)}"
fi
if [ -n "${CONDA_ROOT}" ] && [ -x "$CONDA_ROOT/envs/$ENV_CLIENT_NAME/bin/python" ]; then
  export PY_CLIENT="${PY_CLIENT:-$CONDA_ROOT/envs/$ENV_CLIENT_NAME/bin/python}"
else
  export PY_CLIENT="${PY_CLIENT:-$(command -v python3 || command -v python)}"
fi

# Hardware & policy serving defaults (set port locally via env; never commit lab endpoints)
export CAN_FOLLOWER="${CAN_FOLLOWER:-can0}"
export POLICY_SERVER_HOST="${POLICY_SERVER_HOST:-localhost}"
export POLICY_SERVER_PORT="${POLICY_SERVER_PORT:-}"
export EXECUTION_HORIZON="${EXECUTION_HORIZON:-8}"
export DENOISE_STEPS="${DENOISE_STEPS:-5}"

# External runtime paths (keep bundles, datasets & outputs outside git)
export DATA_ROOT="${DATA_ROOT:-$B601_ROOT/datasets}"
export BUNDLES_ROOT="${BUNDLES_ROOT:-$B601_ROOT/bundles}"
export OUTPUTS_DIR="${OUTPUTS_DIR:-$B601_ROOT/outputs}"
