[← Package README](README.md) · [Repository Root](../../README.md)

# B601-RS × Cosmos Policy — QUICKSTART

> **Status**: Ready (pure B601-RS patch, `19` overlay modules, `33` client modules, sanitized config templates & unit tests populated).  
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

## 5. Real-Robot Server / Client Launch

```bash
# Server side (GPU node): serve exported bundle on loopback HTTP (default :8777)
"$PY_SERVER" -m cosmos_policy.experiments.robot.b601.serve \
  --bundle "$BUNDLES_ROOT/drawer_step18000" \
  --output "$OUTPUTS_DIR/serve_drawer" \
  --port "$POLICY_SERVER_PORT" --denoising-steps "$DENOISE_STEPS"

# Client side (preview resolved config first — touches no hardware):
bash compat/run_episode_native.sh cube --print-config

# Optional read-only preflight before enabling motion:
bash compat/run_episode_native.sh cube --preflight

# Run episode (requires on-site confirmation, clear workspace, and e-stop readiness):
B601_TOP_CAMERA=/dev/v4l/by-id/<front-camera-by-id> \
B601_WRIST_CAMERA=/dev/v4l/by-id/<side-camera-by-id> \
bash compat/run_episode_native.sh cube --duration 50 --robot-init-radius-rad 0.5 --robot-init-seed 42 --robot-init-variant 1
```
