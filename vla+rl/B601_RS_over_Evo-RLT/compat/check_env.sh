#!/usr/bin/env bash
set -euo pipefail

# Read-only environment & policy-registration check (no hardware touched).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$PKG_ROOT/config.sh"

echo "=== Evo-RLT B601-RS Environment Check ==="
echo "EVO_RLT_REPO : $EVO_RLT_REPO"
echo "PY_EVO_RLT   : $PY_EVO_RLT"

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
  "$PY_EVO_RLT" - <<'PY'
from evo_rlt.adapters.lerobot import register

register()

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_policy_config

print("rlt_token config:", PreTrainedConfig.get_choice_class("rlt_token"))
print("rlt_token policy:", get_policy_class("rlt_token"))
print("rlt_ac config   :", type(make_policy_config("rlt_ac")))
PY
)
echo "[ok] environment & policy registration verified"
