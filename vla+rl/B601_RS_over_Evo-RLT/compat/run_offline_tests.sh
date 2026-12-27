#!/usr/bin/env bash
set -euo pipefail

# Run hardware-free Evo-RLT B601-RS regression tests inside $EVO_RLT_REPO.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$PKG_ROOT/config.sh"

if [ ! -d "$EVO_RLT_REPO" ]; then
  echo "ERROR: EVO_RLT_REPO not found: $EVO_RLT_REPO" >&2
  exit 1
fi
if [ ! -x "$PY_EVO_RLT" ]; then
  echo "ERROR: Python binary not executable: $PY_EVO_RLT" >&2
  exit 1
fi

(
  cd "$EVO_RLT_REPO"
  CUDA_VISIBLE_DEVICES='' "$PY_EVO_RLT" -m pytest -q \
    tests/rlt/test_wall_oss_05_integration.py \
    tests/rlt/test_relative_actions_b601.py \
    tests/rlt/test_exp_cycle.py \
    tests/rlt/test_terminal_keyboard.py \
    tests/rlt/test_vla_microbatch.py \
    tests/rebot \
    tests/native_rollout
)
