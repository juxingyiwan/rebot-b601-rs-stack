#!/usr/bin/env bash
set -euo pipefail

# Run hardware-free B601-RS RAP v3 & platform patch unit tests.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$PKG_ROOT/config.sh"

TEST_TARGET="$PKG_ROOT/tests"
if [ -d "$XR_HARNESS_REPO/tests/rebot_b601_rap" ]; then
  TEST_TARGET="$XR_HARNESS_REPO/tests/rebot_b601_rap"
fi

export PYTHONPATH="$XR_HARNESS_REPO/adapters${PYTHONPATH:+:$PYTHONPATH}"
export B601_STATION_EXAMPLE_CONFIG="$PKG_ROOT/configs/station.example.json"
export CUDA_VISIBLE_DEVICES=""
if "$PY_B601" -c "import pytest" >/dev/null 2>&1; then
  exec "$PY_B601" -m pytest -q "$TEST_TARGET"
fi
exec "$PY_B601" -m unittest discover -s "$TEST_TARGET" -v
