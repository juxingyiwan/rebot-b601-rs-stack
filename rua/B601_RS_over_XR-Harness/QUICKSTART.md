[← Package README](README.md) · [Repository Root](../../README.md)

# B601-RS × `XR-Harness` — QUICKSTART

> **Status**: Ready (self-contained RAP v3 adapter, runtime snapshot patch, sanitized templates & `18` offline tests).<br>
> **Hardware prerequisites** (real-robot only): `lerobot_robot_seeed_b601` (`MIT`), `motorbridge`, and SocketCAN `1 Mbps` (`can0`) — see [`data/README.md`](../../data/README.md#0-hardware-driver-prerequisites).

## 1. Load Config & Clone Pinned Upstream

```bash
cd rua/B601_RS_over_XR-Harness
source ./config.sh
mkdir -p "$DEPS_DIR"

git clone "$XR_HARNESS_UPSTREAM_URL" "$XR_HARNESS_REPO"
git -C "$XR_HARNESS_REPO" checkout "$XR_HARNESS_UPSTREAM_COMMIT"
```

## 2. Install & Verify Overlay

```bash
# Optional: set XR_PLATFORM_PY to XR-Harness's platform venv python before install_overlay.sh
# to install the lazy MetaPathFinder atomic snapshot hook (.pth).
export XR_PLATFORM_PY="${XR_PLATFORM_PY:-}"
bash scripts/install_overlay.sh
bash scripts/install_overlay.sh --check
# Revert later if needed:
# bash scripts/install_overlay.sh --revert
```

## 3. Offline Verification (No Hardware Required)

```bash
pip install "$XR_HARNESS_REPO/rap-runtime" numpy pillow pydantic pytest
bash compat/check_env.sh
bash compat/run_offline_tests.sh
```

## 4. Launch Template (Safe Read-Only First)

```bash
# Copy configs/station.example.json -> station.local.json and fill in local UIDs / camera paths
export B601_CONFIG="$PWD/station.local.json"
export B601_RAP_BIND="<HOST>:<PORT>"
export XR_SAM3_URL="http://<SAM3_HOST>:<SAM3_PORT>"

# Terminal 1: Pure-memory fake dry run, or read-only --probe (no torque enable)
bash compat/start_b601_rap.sh --fake
bash compat/start_b601_rap.sh --probe

# Authorized real-robot motion (ONLY after on-site safety confirmation & e-stop ready)
bash compat/start_b601_rap.sh --allow-motion --operator-authorized

# Terminal 2: Write provider-agnostic site config (key injected via env var)
export XR_BRAIN_API_KEY="<YOUR_API_KEY>"
bash compat/configure_xr_harness.sh \
  --sam3-url "$XR_SAM3_URL" \
  --rap-addr "$B601_RAP_BIND" \
  --model "<YOUR_VLM_MODEL>" \
  --base-url "https://api.example.com/v1"
```
