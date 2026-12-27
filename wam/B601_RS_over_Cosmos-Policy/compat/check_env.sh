#!/usr/bin/env bash
set -euo pipefail

# Read-only environment & contract check (no hardware touched).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$PKG_ROOT/config.sh"

CLIENT_DIR="$SCRIPT_DIR/client"

echo "=== Cosmos Policy B601-RS Environment Check ==="
echo "COSMOS_REPO : $COSMOS_REPO"
echo "PY_SERVER   : $PY_SERVER"
echo "PY_CLIENT   : $PY_CLIENT"

ran=0

if [ -x "$PY_SERVER" ] && [ -d "$COSMOS_REPO" ]; then
  ran=1
  (
    cd "$COSMOS_REPO"
    "$PY_SERVER" - <<'PY'
from cosmos_policy.constants import B601_CONSTANTS
import cosmos_policy.datasets.b601_common as b601_common
import cosmos_policy.experiments.robot.b601.wire as b601_wire

print("B601_CONSTANTS:", B601_CONSTANTS)
print("b601_common   :", b601_common.__name__)
print("b601_wire     :", b601_wire.__name__, b601_wire.SCHEMA)
PY
  )
else
  echo "[skip] server check (PY_SERVER or COSMOS_REPO not ready)"
fi

if [ -x "$PY_CLIENT" ]; then
  ran=1
  (
    PYTHONPATH="$CLIENT_DIR" "$PY_CLIENT" - <<'PY'
import wire, home_geometry, front_home, robot_init, zero_servo
print("client modules:", [m.__name__ for m in (wire, home_geometry, front_home, robot_init, zero_servo)])
PY
  )
else
  echo "[skip] PY_CLIENT not executable: $PY_CLIENT"
fi

if [ "$ran" -eq 0 ]; then
  echo "ERROR: Neither server nor client environment is ready." >&2
  exit 1
fi

echo "[ok] environment & pure-B601 contract check completed"
