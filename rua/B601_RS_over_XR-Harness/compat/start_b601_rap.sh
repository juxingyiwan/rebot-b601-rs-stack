#!/usr/bin/env bash
set -euo pipefail

# Safe-by-default launcher for the standalone ReBot B601-RS RAP v3 gRPC server.
# Defaults to read-only --probe (no torque enable). Physical motion requires BOTH
# --allow-motion AND --operator-authorized after on-site safety confirmation.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$PKG_ROOT/config.sh"

FAKE_MODE=0
ALLOW_MOTION=0
OP_AUTH=0
CONFIG="${B601_CONFIG}"
BIND="${B601_RAP_BIND}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fake) FAKE_MODE=1; shift ;;
    --probe) ALLOW_MOTION=0; OP_AUTH=0; shift ;;
    --allow-motion) ALLOW_MOTION=1; shift ;;
    --operator-authorized) OP_AUTH=1; shift ;;
    --config) CONFIG="$2"; shift 2 ;;
    --bind) BIND="$2"; shift 2 ;;
    -h|--help)
      cat <<'USAGE'
Usage: bash compat/start_b601_rap.sh [options]
  --probe                 Read-only mode (DEFAULT; never enables motor torque)
  --fake                  Pure-memory FakeHardware mode (no CAN/USB required)
  --allow-motion          Enable motion (requires --operator-authorized on real hardware)
  --operator-authorized   Confirm on-site operator presence, clear workspace, and e-stop
  --config <PATH>         Station config JSON (default: $B601_CONFIG)
  --bind <HOST:PORT>      RAP v3 gRPC bind address (env: $B601_RAP_BIND; --fake defaults to localhost:0)
USAGE
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ "$FAKE_MODE" -eq 0 && "$ALLOW_MOTION" -eq 1 && "$OP_AUTH" -ne 1 ]]; then
  echo "ERROR: --allow-motion on physical hardware requires --operator-authorized." >&2
  exit 2
fi

if [[ ! -f "$CONFIG" ]]; then
  echo "ERROR: Station config not found: $CONFIG" >&2
  echo "Copy configs/station.example.json locally and fill in your hardware IDs." >&2
  exit 1
fi

if [[ -z "$BIND" ]]; then
  if [[ "$FAKE_MODE" -eq 1 ]]; then
    BIND="localhost:0"
  else
    echo "ERROR: Pass --bind <HOST:PORT> or set B601_RAP_BIND." >&2
    exit 2
  fi
fi

if [[ "$FAKE_MODE" -eq 0 ]]; then
  CAN_INFO="$(ip -details link show "$CAN_FOLLOWER" 2>&1 || true)"
  if ! grep -q "state UP" <<<"$CAN_INFO" || ! grep -q "ERROR-ACTIVE" <<<"$CAN_INFO" || ! grep -q "bitrate 1000000" <<<"$CAN_INFO"; then
    echo "ERROR: $CAN_FOLLOWER is not UP / ERROR-ACTIVE / 1000000 bps:" >&2
    echo "$CAN_INFO" >&2
    exit 1
  fi

  "$PY_B601" - "$CONFIG" "$CAN_FOLLOWER" <<'PY'
import fcntl, json, os, sys, tempfile, time
from pathlib import Path

cfg_path = Path(sys.argv[1]).expanduser().resolve()
can_channel = sys.argv[2]
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
env_lock = os.environ.get("B601_CAN_LOCK_PATH", "").strip()
if env_lock:
    locks = [env_lock]
elif cfg.get("lock_paths"):
    locks = list(cfg["lock_paths"])
else:
    locks = [str(Path(tempfile.gettempdir()) / f"rebot-b601-{can_channel}.lock")]
deadline = time.monotonic() + 3.0
while True:
    fds = []
    busy = None
    try:
        for lp in locks:
            p = Path(lp).expanduser()
            if not p.is_absolute():
                p = (cfg_path.parent / p).resolve()
            p.parent.mkdir(parents=True, exist_ok=True)
            f = p.open("a")
            fds.append(f)
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                busy = str(p)
                break
    finally:
        for f in fds:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            f.close()
    if busy is None:
        sys.exit(0)
    if time.monotonic() >= deadline:
        print(f"ERROR: hardware lock busy (>3s): {busy}", file=sys.stderr)
        sys.exit(1)
    time.sleep(0.2)
PY
fi

RAP_ARGS=(-m rebot_b601_rap --config "$CONFIG" --bind "$BIND")
if [[ "$FAKE_MODE" -eq 1 ]]; then
  RAP_ARGS+=(--fake)
fi
if [[ "$ALLOW_MOTION" -eq 1 ]]; then
  RAP_ARGS+=(--allow-motion)
  [[ "$OP_AUTH" -eq 1 ]] && RAP_ARGS+=(--operator-authorized)
else
  RAP_ARGS+=(--probe)
fi

export PYTHONPATH="$XR_HARNESS_REPO/adapters${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY_B601" "${RAP_ARGS[@]}"
