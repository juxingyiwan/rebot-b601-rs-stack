[← Package README](README.md) · [Repository Root](../../README.md)

# B601-RS × Evo-RLT — QUICKSTART

> **Status**: Ready (patch, overlay, scripts, sanitized config templates & 60 regression tests populated).  
> **Hardware prerequisites** (real-robot only): `lerobot_robot_seeed_b601` (`MIT`) + SocketCAN `1 Mbps` (`can0` / `can1`) — see [`data/README.md`](../../data/README.md#0-hardware-driver-prerequisites).

## 1. Load Config & Clone Pinned Upstream

```bash
cd vla+rl/B601_RS_over_Evo-RLT
source ./config.sh
mkdir -p "$DEPS_DIR"

git clone "$EVO_RLT_UPSTREAM_URL" "$EVO_RLT_REPO"
git -C "$EVO_RLT_REPO" checkout "$EVO_RLT_UPSTREAM_COMMIT"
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

## 4. Pipeline Stages (Summary)

- **Cube2Box** (`pi0.5`): Stage 1 SFT → Stage 2 RL-Token (`60k`) → Stage 3 Transition Cache → Stage 4 Offline Chunk AC (`50k`, `beta=0.3`) → Stage 5 Dual-CAN HIL (`rtc=true`, `defer_encoding=true`) → Stage 6 Clean `50:50` Mixed AC (`10k`/round).
- **ScrewBulb** (`Wall-OSS-0.5`): SFT (`step 005892`, chunk-anchor relative arm actions, `apply_zero_offset=false`, `rtc=false`, unconditional lazy tokenization) → RL-Token (`10k`) → Transition Cache (`21,049` train / `2,287` val transitions) → Offline Chunk AC (`50k`, `beta=0.3`) → Dual-CAN HIL (`50:50` mix, `10` HIL eps; **`8/10`** `Wall-OSS-0.5` SFT → **`10/10`** HIL `r01`).

> Do not run any motor-enabling or CAN-actuating command without on-site operator confirmation and clear workspace.
