[← Package README](README.md) · [Repository Root](../../README.md)

# B601-RS × Cosmos Policy — QUICKSTART

> **Status**: Ready (Base Direct Policy patch, `19` overlay modules, `33` client modules, sanitized config templates & `39` pytest suites / `50` `.py` files populated).<br>
> **Hardware prerequisites** (real-robot only): `lerobot_robot_seeed_b601` (`MIT`) + SocketCAN `1 Mbps` (`can0`) — see [`data/README.md`](../../data/README.md#0-hardware-driver-prerequisites).

## 1. Load Config & Clone Pinned Upstream

```bash
cd wam/B601_RS_over_Cosmos-Policy
source ./config.sh
mkdir -p "$DEPS_DIR"

git clone "$COSMOS_UPSTREAM_URL" "$COSMOS_REPO"
git -C "$COSMOS_REPO" checkout "$COSMOS_UPSTREAM_COMMIT"
```

## 2. Apply Patch & Overlay

```bash
bash scripts/install_overlay.sh
bash scripts/install_overlay.sh --check
# Revert later if needed:
# bash scripts/install_overlay.sh --revert
```

## 3. Offline Checks (No Hardware Required)

```bash
bash compat/check_env.sh
bash compat/run_offline_tests.sh
```

## 4. Data Preparation, FSDP Fine-Tuning, Export & Offline Eval

```bash
cd "$COSMOS_REPO"
# 1) Convert LeRobot v3.0 demos into real t+16 windows + min/max [-1, 1] stats
#    (override --primary-camera front --wrist-camera side if not using default top/wrist)
"$PY_SERVER" -m cosmos_policy.datasets.prepare_b601_data --help
# 2) Cache task T5 text embeddings
"$PY_SERVER" -m cosmos_policy.datasets.save_b601_t5_text_embeddings --help
# 3) Distributed bf16 FSDP fine-tuning (global batch 128, AdamW lr=1e-4)
B601_TASK=drawer "$PY_SERVER" -m cosmos_policy.experiments.robot.b601.train --help
# 4) Export DCP checkpoint to self-contained SHA-256 inference bundle
"$PY_SERVER" -m cosmos_policy.experiments.robot.b601.export_checkpoint --help
# 5) Run open-loop offline evaluation before real-robot deployment
"$PY_SERVER" -m cosmos_policy.experiments.robot.b601.eval_offline --help
```

## 5. Real-Robot Server / Client Launch (Matched Task Example: `drawer`)

```bash
export POLICY_SERVER_HOST="<POLICY_HOST>"
export POLICY_SERVER_PORT="<POLICY_PORT>"

# Server side (GPU node): serve exported bundle on loopback HTTP
"$PY_SERVER" -m cosmos_policy.experiments.robot.b601.serve \
  --bundle "$BUNDLES_ROOT/drawer_step18000" \
  --output "$OUTPUTS_DIR/serve_drawer" \
  --host "$POLICY_SERVER_HOST" --port "$POLICY_SERVER_PORT" --denoising-steps "$DENOISE_STEPS"

# Client side (preview resolved config first — touches no hardware; POLICY_SERVER_PORT overrides placeholder):
POLICY_SERVER_PORT="$POLICY_SERVER_PORT" bash compat/run_episode_native.sh drawer --print-config

# Read-only preflight (default mode of run_episode_native.sh; no torque enable):
bash compat/run_episode_native.sh drawer --preflight

# Authorized real-robot episode (ONLY after on-site confirmation, clear workspace & e-stop ready):
B601_TOP_CAMERA="<FRONT_CAMERA_DEVICE>" \
B601_WRIST_CAMERA="<SIDE_CAMERA_DEVICE>" \
bash compat/run_episode_native.sh drawer --execute --operator-authorized \
  --duration 50 --robot-init-radius-rad 0.5 --robot-init-seed 42 --robot-init-variant 1
```
