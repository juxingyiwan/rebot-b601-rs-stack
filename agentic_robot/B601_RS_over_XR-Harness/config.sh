#!/usr/bin/env bash
# =============================================================================
#  B601-RS x XR-Harness — Single Configuration Entry (Template)
#  Usage: source ./config.sh
#  Every variable uses ${VAR:-default} so callers may override via env.
# =============================================================================

_B601_SELF="$(readlink -f "${BASH_SOURCE[0]}")"
export B601_ROOT="${B601_ROOT:-$(cd "$(dirname "$_B601_SELF")" && pwd)}"

# Upstream repository (cloned into native/, never edited directly)
export DEPS_DIR="${DEPS_DIR:-$B601_ROOT/native}"
export XR_HARNESS_REPO="${XR_HARNESS_REPO:-$DEPS_DIR/xr-harness}"
export XR_HARNESS_UPSTREAM_URL="${XR_HARNESS_UPSTREAM_URL:-https://github.com/X-Square-Robot/xr-harness.git}"
export XR_HARNESS_UPSTREAM_COMMIT="${XR_HARNESS_UPSTREAM_COMMIT:-4156958d06ce5a6acf6c74662d5933430df7d534}"

# Isolated Python environments (B601 RAP v3 server & optional XR-Harness platform venv)
export PY_B601="${PY_B601:-$(command -v python3 || command -v python)}"
export XR_PLATFORM_PY="${XR_PLATFORM_PY:-$XR_HARNESS_REPO/var/runtime/platform-venv/bin/python}"

# Local RAP v3 gRPC server & station config template
export B601_CONFIG="${B601_CONFIG:-$B601_ROOT/configs/station.example.json}"
export B601_RAP_HOST="${B601_RAP_HOST:-127.0.0.1}"
export B601_RAP_PORT="${B601_RAP_PORT:-50056}"
export B601_RAP_BIND="${B601_RAP_BIND:-${B601_RAP_HOST}:${B601_RAP_PORT}}"
export CAN_FOLLOWER="${CAN_FOLLOWER:-can0}"

# Provider-agnostic Brain & SAM3 endpoints (override locally; never commit secrets)
export XR_SAM3_URL="${XR_SAM3_URL:-}"
export XR_BRAIN_MODEL="${XR_BRAIN_MODEL:-}"
export XR_BRAIN_BASE_URL="${XR_BRAIN_BASE_URL:-}"
