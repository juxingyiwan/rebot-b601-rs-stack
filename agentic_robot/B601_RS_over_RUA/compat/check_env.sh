#!/usr/bin/env bash
set -euo pipefail

# Read-only environment & registration check (no hardware touched).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$PKG_ROOT/config.sh"

echo "=== uni-robot-agent B601-RS Environment Check ==="
echo "RUA_REPO : $RUA_REPO"
echo "PY_B601  : $PY_B601"
echo "PY_ACTOR : $PY_ACTOR"

if [ ! -d "$RUA_REPO" ]; then
  echo "ERROR: RUA_REPO not found: $RUA_REPO" >&2
  exit 1
fi

ran=0

if [ -x "$PY_B601" ]; then
  ran=1
  (
    cd "$RUA_REPO"
    "$PY_B601" - <<'PY'
from uni_robot_agent.integrations.rebot_b601 import RebotB601Options, get_integration_spec

spec = get_integration_spec()
print("rebot_b601 options :", RebotB601Options.__name__)
print("rebot_b601 profiles:", sorted(spec.tool_profiles.keys()))
PY
  )
else
  echo "[skip] PY_B601 not executable: $PY_B601"
fi

if [ -x "$PY_ACTOR" ]; then
  ran=1
  (
    cd "$RUA_REPO"
    "$PY_ACTOR" - <<'PY'
from uni_robot_agent.services.actor.registry import backend_names, get_backend
import uni_robot_agent.services.actor.backends.walloss05 as walloss05_pkg

names = backend_names()
assert "walloss05" in names, f"walloss05 missing from actor registry: {names}"
defn = get_backend("walloss05")
print("walloss05 registry :", defn)
print("walloss05 package  :", walloss05_pkg.__name__)
PY
  )
else
  echo "[skip] PY_ACTOR not executable: $PY_ACTOR"
fi

if [ "$ran" -eq 0 ]; then
  echo "ERROR: Neither PY_B601 nor PY_ACTOR is executable." >&2
  exit 1
fi

echo "[ok] environment & registration check completed"
