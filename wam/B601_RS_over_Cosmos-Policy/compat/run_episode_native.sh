#!/usr/bin/env bash
set -euo pipefail

# Pure ReBot B601-RS episode launcher for Cosmos Policy.
# Supports --print-config (dry preview with full option validation; no hardware touched).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$PKG_ROOT/config.sh"

CLIENT_DIR="$SCRIPT_DIR/client"
TASK="${1:-}"
case "$TASK" in
  cube|bowl|grasp_cube_to_bowl) TASK_FILE="grasp_cube_to_bowl"; shift ;;
  pen|pick_pen) TASK_FILE="pick_pen"; shift ;;
  drawer|closed_top_drawer) TASK_FILE="closed_top_drawer"; shift ;;
  -h|--help)
    echo "Usage: bash compat/run_episode_native.sh {cube|pen|drawer} [--print-config|--preflight|--execute --operator-authorized] [episode.py options]"
    exit 0
    ;;
  *)
    echo "Usage: bash compat/run_episode_native.sh {cube|pen|drawer} [--print-config|--preflight|--execute --operator-authorized] [episode.py options]" >&2
    exit 2
    ;;
esac

CONFIG_DIR="${B601_CONFIG_DIR:-$PKG_ROOT/configs}"
if [ -f "$CONFIG_DIR/tasks/${TASK_FILE}.json" ]; then
  TASK_CONFIG="$CONFIG_DIR/tasks/${TASK_FILE}.json"
else
  TASK_CONFIG="$CONFIG_DIR/tasks/${TASK_FILE}.example.json"
fi

if [ -n "${MAX_SMOOTHING_TIME_RATIO:-}" ]; then
  echo "ERROR: MAX_SMOOTHING_TIME_RATIO was removed: preserve endpoints and allow retiming." >&2
  exit 2
fi

DISPLAY_DATA="${DISPLAY_DATA:-true}"
STARTUP_HOME="${STARTUP_HOME:-true}"
STARTUP_GRIPPER_SPEED_DEG_S="${STARTUP_GRIPPER_SPEED_DEG_S:-60}"
EXECUTION_HORIZON="${EXECUTION_HORIZON:-8}"
SMOOTH_ACTIONS="${SMOOTH_ACTIONS:-false}"
ARM_SPEED_DEG_S="${ARM_SPEED_DEG_S:-75}"
ARM_ACCEL_DEG_S2="${ARM_ACCEL_DEG_S2:-300}"
GRIPPER_SPEED_DEG_S="${GRIPPER_SPEED_DEG_S:-180}"
GRIPPER_ACCEL_DEG_S2="${GRIPPER_ACCEL_DEG_S2:-720}"
SAVE_WAM_VIDEO="${SAVE_WAM_VIDEO:-false}"
WAM_DENOISING_STEPS="${WAM_DENOISING_STEPS:-1}"
WAM_VIDEO_FPS="${WAM_VIDEO_FPS:-2}"

ROBOT_INIT_RADIUS_RAD="${ROBOT_INIT_RADIUS_RAD:-0}"
ROBOT_INIT_SEED="${ROBOT_INIT_SEED:-42}"
ROBOT_INIT_VARIANT="${ROBOT_INIT_VARIANT:-1}"
ROBOT_INIT_SPEED_DEG_S="${ROBOT_INIT_SPEED_DEG_S:-5}"
ROBOT_INIT_ACCEL_DEG_S2="${ROBOT_INIT_ACCEL_DEG_S2:-20}"
ROBOT_INIT_HOLD_SECONDS="${ROBOT_INIT_HOLD_SECONDS:-0.5}"
ROBOT_INIT_TARGET_TOLERANCE_DEG="${ROBOT_INIT_TARGET_TOLERANCE_DEG:-1.5}"
ROBOT_INIT_SETTLE_TIMEOUT_S="${ROBOT_INIT_SETTLE_TIMEOUT_S:-10}"

PRINT_ONLY=0
RUN_MODE="--preflight"
OPERATOR_AUTHORIZED=0
OUTPUT_DIR="${OUTPUT_DIR:-}"
EXTRA_ARGS=()
i=0
args=("$@")
while [ "$i" -lt "${#args[@]}" ]; do
  arg="${args[$i]}"
  case "$arg" in
    --print-config) PRINT_ONLY=1 ;;
    --preflight|--execute) RUN_MODE="$arg" ;;
    --operator-authorized) OPERATOR_AUTHORIZED=1 ;;
    --output)
      i=$((i + 1))
      OUTPUT_DIR="${args[$i]:-}"
      ;;
    --output=*) OUTPUT_DIR="${arg#--output=}" ;;
    *) EXTRA_ARGS+=("$arg") ;;
  esac
  i=$((i + 1))
done

if [ "$PRINT_ONLY" -eq 0 ] && [ "$RUN_MODE" = "--execute" ] && [ "$OPERATOR_AUTHORIZED" -ne 1 ]; then
  echo "ERROR: --execute on physical B601-RS hardware requires --operator-authorized." >&2
  exit 2
fi

if [ -z "$OUTPUT_DIR" ]; then
  OUTPUT_DIR="${OUTPUTS_DIR}/rollouts/${TASK_FILE}_$(date +%Y%m%d_%H%M%S)"
fi

PY_BIN="${PY_CLIENT}"
if [ ! -x "$PY_BIN" ]; then
  PY_BIN="$(command -v python3 || command -v python)"
fi

RESOLVED_JSON="$(
  PYTHONPATH="$CLIENT_DIR${PYTHONPATH:+:$PYTHONPATH}" "$PY_BIN" - "$TASK_CONFIG" "$OUTPUT_DIR" "$RUN_MODE" \
    --display-data "$DISPLAY_DATA" \
    --startup-home "$STARTUP_HOME" \
    --startup-gripper-speed-deg-s "$STARTUP_GRIPPER_SPEED_DEG_S" \
    --execution-horizon "$EXECUTION_HORIZON" \
    --smooth-actions "$SMOOTH_ACTIONS" \
    --arm-speed-deg-s "$ARM_SPEED_DEG_S" \
    --arm-accel-deg-s2 "$ARM_ACCEL_DEG_S2" \
    --gripper-speed-deg-s "$GRIPPER_SPEED_DEG_S" \
    --gripper-accel-deg-s2 "$GRIPPER_ACCEL_DEG_S2" \
    --save-wam-video "$SAVE_WAM_VIDEO" \
    --wam-denoising-steps "$WAM_DENOISING_STEPS" \
    --wam-video-fps "$WAM_VIDEO_FPS" \
    --robot-init-radius-rad "$ROBOT_INIT_RADIUS_RAD" \
    --robot-init-seed "$ROBOT_INIT_SEED" \
    --robot-init-variant "$ROBOT_INIT_VARIANT" \
    --robot-init-speed-deg-s "$ROBOT_INIT_SPEED_DEG_S" \
    --robot-init-accel-deg-s2 "$ROBOT_INIT_ACCEL_DEG_S2" \
    --robot-init-hold-seconds "$ROBOT_INIT_HOLD_SECONDS" \
    --robot-init-target-tolerance-deg "$ROBOT_INIT_TARGET_TOLERANCE_DEG" \
    --robot-init-settle-timeout-s "$ROBOT_INIT_SETTLE_TIMEOUT_S" \
    "${EXTRA_ARGS[@]}" <<'PY'
import argparse, json, os, sys
from runtime_config import (
    load_profile,
    parse_bool,
    validate_display_options,
    validate_execution_horizon,
    validate_smoothing_options,
    validate_startup_options,
    episode_argv,
)

cfg_path, output_dir, run_mode = sys.argv[1], sys.argv[2], sys.argv[3]
raw_args = sys.argv[4:]
for a in raw_args:
    if a == "--max-smoothing-time-ratio" or a.startswith("--max-smoothing-time-ratio="):
        raise SystemExit("ERROR: --max-smoothing-time-ratio was removed")

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--endpoint")
parser.add_argument("--display-data", "--display_data", type=parse_bool)
parser.add_argument("--startup-home", "--startup_home", type=parse_bool)
parser.add_argument("--startup-gripper-speed-deg-s", "--startup_gripper_speed_deg_s", type=float)
parser.add_argument("--execution-horizon", "--execution_horizon", type=int)
parser.add_argument("--smooth-actions", "--smooth_actions", type=parse_bool)
parser.add_argument("--arm-speed-deg-s", "--arm_speed_deg_s", type=float)
parser.add_argument("--arm-accel-deg-s2", "--arm_accel_deg_s2", type=float)
parser.add_argument("--gripper-speed-deg-s", "--gripper_speed_deg_s", type=float)
parser.add_argument("--gripper-accel-deg-s2", "--gripper_accel_deg_s2", type=float)
parser.add_argument("--save-wam-video", "--save_wam_video", type=parse_bool)
parser.add_argument("--wam-denoising-steps", "--wam_denoising_steps", type=int)
parser.add_argument("--wam-video-fps", "--wam_video_fps", type=int)
parser.add_argument("--robot-init-radius-rad", type=float)
parser.add_argument("--robot-init-seed", type=int)
parser.add_argument("--robot-init-variant", type=int)
parser.add_argument("--robot-init-speed-deg-s", type=float)
parser.add_argument("--robot-init-accel-deg-s2", type=float)
parser.add_argument("--robot-init-hold-seconds", type=float)
parser.add_argument("--robot-init-target-tolerance-deg", type=float)
parser.add_argument("--robot-init-settle-timeout-s", type=float)

ns, unknown = parser.parse_known_args(raw_args)
endpoint_override = ns.endpoint
if not endpoint_override:
    env_port = os.environ.get("POLICY_SERVER_PORT", "").strip()
    if env_port:
        env_host = os.environ.get("POLICY_SERVER_HOST", "localhost").strip() or "localhost"
        host_fmt = f"[{env_host}]" if ":" in env_host and not env_host.startswith("[") else env_host
        endpoint_override = f"http://{host_fmt}:{env_port}"
profile = load_profile(cfg_path, require_model=False, endpoint_override=endpoint_override)
for k, v in vars(ns).items():
    if v is not None:
        profile[k] = v

validate_display_options(profile)
validate_startup_options(profile)
validate_execution_horizon(profile)
validate_smoothing_options(profile)

argv = episode_argv(profile, output_dir, preflight=(run_mode == "--preflight")) + unknown
print(json.dumps({"config": cfg_path, "profile": profile, "argv": argv}, indent=2))
PY
)"

if [ "$PRINT_ONLY" -eq 1 ]; then
  printf '%s\n' "$RESOLVED_JSON"
  exit 0
fi

mapfile -t EPISODE_ARGV < <(
  "$PY_BIN" -c 'import json,sys; argv=json.loads(sys.argv[1])["argv"]; args=argv[3:] if len(argv)>=3 and argv[2].endswith("episode.py") else argv; [print(x) for x in args]' "$RESOLVED_JSON"
)
export B601_CLIENT_CONFIG="$TASK_CONFIG"
export B601_CAN_CHANNEL="$CAN_FOLLOWER"
export PYTHONPATH="$CLIENT_DIR${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY_CLIENT" "$CLIENT_DIR/episode.py" "${EPISODE_ARGV[@]}"
