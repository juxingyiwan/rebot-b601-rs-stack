#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage:" >&2
  echo "  bash scripts/debug_step.sh <step_name> -- <command> [args...]" >&2
  echo "  bash scripts/debug_step.sh <step_name> <<'SH'" >&2
  exit 2
fi

STEP_NAME="$1"
shift

if [[ ! "$STEP_NAME" =~ ^[A-Za-z0-9_.-]+$ ]]; then
  echo "Invalid step_name '$STEP_NAME' (use letters, digits, _, ., - only)." >&2
  exit 2
fi

if [ "${1:-}" = "--" ]; then
  shift
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEBUG_ROOT="${EVO_RLT_DEBUG_ROOT:-$REPO_ROOT/debug_logs}"
TS="$(date +%Y%m%d_%H%M%S)"
RUN_ID="${TS}_${STEP_NAME}"
LOG_DIR="$DEBUG_ROOT/$RUN_ID"
while [ -e "$LOG_DIR" ]; do
  RUN_ID="${TS}_$$_${STEP_NAME}"
  LOG_DIR="$DEBUG_ROOT/$RUN_ID"
done

mkdir -p "$LOG_DIR/runtime" "$LOG_DIR/smoke_outputs" "$DEBUG_ROOT/steps"
ln -sfn "$LOG_DIR" "$DEBUG_ROOT/latest"
ln -sfn "$LOG_DIR" "$DEBUG_ROOT/steps/$STEP_NAME"

export EVO_RLT_DEBUG_LOG_DIR="$LOG_DIR"
export EVO_RLT_SMOKE_OUT="$LOG_DIR/smoke_outputs"
export PYTHONUNBUFFERED=1

PY_BIN="$(command -v python || command -v python3)"
START_ISO="$("$PY_BIN" -c 'from datetime import datetime, timezone; print(datetime.now(timezone.utc).astimezone().isoformat())')"
START_EPOCH="$("$PY_BIN" -c 'import time; print(time.time())')"
GIT_HEAD="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"

if [ $# -gt 0 ]; then
  MODE="cmd"
  CMD_STR="$*"
else
  MODE="script"
  cat > "$LOG_DIR/step_script.sh"
  CMD_STR="bash -eo pipefail $LOG_DIR/step_script.sh"
fi

"$PY_BIN" - "$LOG_DIR" "$STEP_NAME" "$RUN_ID" "$START_ISO" "$MODE" "$CMD_STR" "$GIT_HEAD" "$REPO_ROOT" <<'PY'
import json, os, socket, sys
from pathlib import Path

log_dir, step_name, run_id, start_iso, mode, cmd_str, git_head, repo_root = sys.argv[1:9]
meta = {
    "step": step_name,
    "run_id": run_id,
    "started_at": start_iso,
    "mode": mode,
    "command": cmd_str,
    "host": socket.gethostname(),
    "user": os.environ.get("USER", ""),
    "cwd": os.getcwd(),
    "repo_root": repo_root,
    "conda_prefix": os.environ.get("CONDA_PREFIX", ""),
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    "git_head": git_head,
    "debug_log_dir": log_dir,
    "smoke_outputs_dir": os.environ.get("EVO_RLT_SMOKE_OUT", ""),
}
(Path(log_dir) / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
PY

FIFO_DIR="$(mktemp -d -t evo_rlt_dbg.XXXXXX)"
FIFO_PATH="$FIFO_DIR/stream.fifo"
mkfifo "$FIFO_PATH"
TEE_PID=""
FINALIZED=0

finalize() {
  local rc="$1"
  if [ "$FINALIZED" -eq 1 ]; then
    return
  fi
  FINALIZED=1
  if [ -n "$TEE_PID" ]; then
    exec 1>&3 2>&4 3>&- 4>&- 2>/dev/null || true
    wait "$TEE_PID" 2>/dev/null || true
    TEE_PID=""
  fi
  rm -rf "$FIFO_DIR"
  printf '%s\n' "$rc" > "$LOG_DIR/exit_code"
  local end_iso end_epoch
  end_iso="$("$PY_BIN" -c 'from datetime import datetime, timezone; print(datetime.now(timezone.utc).astimezone().isoformat())')"
  end_epoch="$("$PY_BIN" -c 'import time; print(time.time())')"
  "$PY_BIN" - "$LOG_DIR" "$STEP_NAME" "$RUN_ID" "$rc" "$START_ISO" "$end_iso" "$START_EPOCH" "$end_epoch" <<'PY'
import json, sys
from pathlib import Path

log_dir, step, run_id, rc_s, s_iso, e_iso, s_ep, e_ep = sys.argv[1:9]
rc = int(rc_s)
dur = round(max(0.0, float(e_ep) - float(s_ep)), 3)
summary = {
    "step": step,
    "run_id": run_id,
    "status": "PASS" if rc == 0 else "FAIL",
    "exit_code": rc,
    "started_at": s_iso,
    "finished_at": e_iso,
    "duration_s": dur,
    "log_dir": log_dir,
}
(Path(log_dir) / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
status = summary["status"]
print(f"\n[DEBUG {status}] {step} (exit={rc}, {dur}s) | log: {log_dir}")
PY
}

echo "[DEBUG START] $STEP_NAME | log_dir: $LOG_DIR"
tee -a "$LOG_DIR/console.log" < "$FIFO_PATH" &
TEE_PID=$!
exec 3>&1 4>&2
exec >"$FIFO_PATH" 2>&1

RC=1
set +e
trap 'rc=$?; finalize "$rc"; trap - EXIT; exit "$rc"' EXIT
if [ "$MODE" = "cmd" ]; then
  "$@"
  RC=$?
else
  bash -eo pipefail "$LOG_DIR/step_script.sh"
  RC=$?
fi
set -e
finalize "$RC"
trap - EXIT
exit "$RC"
