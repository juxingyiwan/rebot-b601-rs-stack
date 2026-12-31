[← Package README](README.md) · [Repository Root](../../README.md)

# B601-RS × Evo-RLT — QUICKSTART

> **Status**: Ready (patch, overlay, scripts, sanitized config templates, restored fail-closed safety guardrails & 60 test modules).  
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

## 4. Site Config Templates & Iterative Offline-to-Online HIL-RL Stages

Copy the sanitized templates from `configs/` into `$EVO_RLT_REPO/configs/hardware/` (stripping `.example`) before running hardware-bound commands:

- `b601_execution_inhibit.example.json` (defaults to `inhibited: true` fail-closed)
- `dual_rebot_identity.example.json` (dual-CAN UIDs & calibration survey binding)
- `dual_rebot_record.example.json` (recording camera/FPS/task contract)
- `dual_rebot_deflection_pending.example.json` (leader manual guidance profile)

Preview planning options without hardware access:

```bash
PYTHONPATH="$EVO_RLT_REPO/src:$EVO_RLT_REPO" "$PY_EVO_RLT" -m evo_rlt.cli.rebot_plan --help
```

- **Cube2Box** (`pi0.5`): Stage 1 SFT → Stage 2 RL-Token (`60k`) → Stage 3 Transition Cache → Stage 4 Pure Offline Chunk AC (`50k`, `beta=0.3`) → Stage 5 Dual-CAN HIL Collection (`rtc=true`, `defer_encoding=true`, `model_updates_during_recording=False`) → Stage 6 Clean `50:50` Mixed AC (`10k`/round) → `0%`-HIL autonomous eval (`3/10 → 7/10`, `n=10`).
- **ScrewBulb** (`Wall-OSS-0.5`): SFT (`step 005892`, chunk-anchor relative arm actions, `apply_zero_offset=false`, `rtc=false`, 30 Hz intra-chunk / ~11.4 Hz closed-loop, unconditional lazy tokenization) → RL-Token (10k) → Transition Cache (21,049 train / 2,287 val transitions) → Pure Offline Chunk AC (50k, `beta=0.3`) → 10 HIL corrective eps → offline 50:50 re-training → **0%-HIL autonomous eval r01: 10/10** (*n*=10 pilot; vs. 8/10 SFT).

> Do not run any motor-enabling or CAN-actuating command without on-site operator confirmation and clear workspace.
