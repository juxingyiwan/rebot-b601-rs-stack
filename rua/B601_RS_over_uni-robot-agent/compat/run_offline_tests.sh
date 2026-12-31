#!/usr/bin/env bash
set -euo pipefail

# Run hardware-free uni-robot-agent B601-RS and Wall-OSS-0.5 Actor tests inside $RUA_REPO.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$PKG_ROOT/config.sh"

if [ ! -d "$RUA_REPO" ]; then
  echo "ERROR: RUA_REPO not found: $RUA_REPO" >&2
  exit 1
fi
if [ ! -x "$PY_B601" ]; then
  echo "ERROR: PY_B601 not executable: $PY_B601" >&2
  exit 1
fi
if [ ! -x "$PY_ACTOR" ]; then
  echo "ERROR: PY_ACTOR not executable: $PY_ACTOR" >&2
  exit 1
fi

(
  cd "$RUA_REPO"
  CUDA_VISIBLE_DEVICES='' "$PY_B601" -m pytest -q \
    tests/test_rebot_b601_integration.py \
    tests/test_rebot_b601_kinematics.py \
    tests/test_rebot_b601_safety.py \
    tests/test_rebot_b601_hybrid.py
  CUDA_VISIBLE_DEVICES='' "$PY_ACTOR" -m pytest -q \
    tests/test_walloss05_actor.py
)
