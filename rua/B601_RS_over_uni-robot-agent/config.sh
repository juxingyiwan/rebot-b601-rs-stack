#!/usr/bin/env bash
# =============================================================================
#  B601-RS x uni-robot-agent — Single Configuration Entry (Template)
#  Usage: source ./config.sh
#  Every variable uses ${VAR:-default} so callers may override via env.
# =============================================================================

_B601_SELF="$(readlink -f "${BASH_SOURCE[0]}")"
export B601_ROOT="${B601_ROOT:-$(cd "$(dirname "$_B601_SELF")" && pwd)}"

# Upstream repository (cloned into native/, never edited directly)
export DEPS_DIR="${DEPS_DIR:-$B601_ROOT/native}"
export RUA_REPO="${RUA_REPO:-$DEPS_DIR/uni-robot-agent}"
export RUA_UPSTREAM_URL="${RUA_UPSTREAM_URL:-https://github.com/Open-RUA/uni-robot-agent.git}"
export RUA_UPSTREAM_COMMIT="${RUA_UPSTREAM_COMMIT:-96c72ba9dc6f840deac8ff5cba001c91f4100bd2}"

# Isolated Python environments (agent / hardware / standalone actor)
export CONDA_ROOT="${CONDA_ROOT:-$(conda info --base 2>/dev/null || true)}"
export ENV_B601_NAME="${ENV_B601_NAME:-uni-robot-b601}"
export ENV_ACTOR_NAME="${ENV_ACTOR_NAME:-uni-robot-walloss05}"
if [ -n "${CONDA_ROOT}" ] && [ -x "$CONDA_ROOT/envs/$ENV_B601_NAME/bin/python" ]; then
  export PY_B601="${PY_B601:-$CONDA_ROOT/envs/$ENV_B601_NAME/bin/python}"
else
  export PY_B601="${PY_B601:-$(command -v python3 || command -v python)}"
fi
if [ -n "${CONDA_ROOT}" ] && [ -x "$CONDA_ROOT/envs/$ENV_ACTOR_NAME/bin/python" ]; then
  export PY_ACTOR="${PY_ACTOR:-$CONDA_ROOT/envs/$ENV_ACTOR_NAME/bin/python}"
else
  export PY_ACTOR="${PY_ACTOR:-$(command -v python3 || command -v python)}"
fi

# Local service host & ports (set locally via env; never commit lab endpoints)
export RUA_HOST="${RUA_HOST:-localhost}"
export RUA_ENV_PORT="${RUA_ENV_PORT:-}"
export RUA_ACTOR_PORT="${RUA_ACTOR_PORT:-}"
export RUA_MONITOR_PORT="${RUA_MONITOR_PORT:-}"

# Hardware & config placeholders (override locally, never commit secrets)
export CAN_FOLLOWER="${CAN_FOLLOWER:-can0}"
export ENV_CONFIG="${ENV_CONFIG:-$B601_ROOT/configs/rebot_b601_direct.example.json}"
export ACTOR_CONFIG="${ACTOR_CONFIG:-$B601_ROOT/configs/rebot_b601_walloss05.example.toml}"
