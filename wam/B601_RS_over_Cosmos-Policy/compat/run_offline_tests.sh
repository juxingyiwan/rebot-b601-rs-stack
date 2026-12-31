#!/usr/bin/env bash
set -euo pipefail

# Run hardware-free pure-B601 Cosmos Policy client regression tests.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$PKG_ROOT/config.sh"

CLIENT_DIR="$SCRIPT_DIR/client"
TEST_DIR="$PKG_ROOT/tests"

if [ ! -x "$PY_CLIENT" ]; then
  echo "ERROR: PY_CLIENT not executable: $PY_CLIENT" >&2
  exit 1
fi

B601_CLIENT_CONFIG="$TEST_DIR/fixtures/real_v0.test.json" \
PYTHONPATH="$CLIENT_DIR:$TEST_DIR${COSMOS_REPO:+:$COSMOS_REPO}" \
  CUDA_VISIBLE_DEVICES='' \
  "$PY_CLIENT" -m pytest -q "$TEST_DIR"
