[← Back to Repository Root](../README.md) · [Package README](../wam/B601_RS_over_Cosmos-Policy/README.md)

# Cosmos Policy × ReBot B601-RS (Base Direct Policy)

Base Direct Policy real-robot adaptation built on [`NVlabs/cosmos-policy`](https://github.com/NVlabs/cosmos-policy) (`18a2acc`). All unrelated experimental modules and simulation research branches are intentionally excluded — this track covers end-to-end Seeed ReBot B601-RS data preparation, Cosmos-Predict2-2B distributed fine-tuning, bundle export, offline evaluation, and hardened real-robot deployment.

> [!NOTE]
> **Verification positioning**: Real-robot results on this track represent qualitative deployment verification (rollout demonstrations + software regression tests; systematic *k*/*N* success-rate and chunk-latency benchmarks are pending). Policy execution uses direct policy inference without test-time search or MPC; `wam_prediction.py` is diagnostic visualization only and does not alter executed actions.

## 1. Model & Data Contract

| Property | Specification |
| --- | --- |
| Backbone | Cosmos-Predict2-2B (policy + world-dynamics joint training; direct policy inference) |
| Cameras | `b601_common.py` defaults: `observation.images.top` → `primary`, `observation.images.wrist` → `wrist` (224×224 RGB); `prepare_b601_data.py` supports `--primary-camera` / `--wrist-camera` overrides (e.g., `front` / `side`) |
| State / Action | 6-DoF arm + 1-DoF gripper (7-D action) preserved at recording order/sign/scale; min/max normalized to [-1, 1] |
| Action Horizon | 16×7 chunks using true t+16 future observations (no fabricated tail frames) |
| Language Conditioning | Per-task cached T5 text embeddings |
| Source Frequency Caveat | 30 Hz LeRobot v3.0 data; retains pretrained `fps=16` condition bucket (time-scale conditioning caveat) |

### Verified Tabletop Datasets

| Task Key | Exact Instruction (`train.py`) | Episodes | Raw Frames |
| --- | --- | :---: | :---: |
| `drawer` | *"Grasp the cube into the closed top drawer"* | 100 | 49,907 |
| `bowl` | *"Grasp the cube to the bowl"* | 50 | 19,075 |
| `pen` | *"Grasp the pen to the box"* | 50 | 16,991 |

## 2. Distributed Fine-Tuning & Bundle Export

- **Training entry**: `cosmos_policy.experiments.robot.b601.train` registering `cosmos_predict2_2b_b601_finetune` (with per-task defaults `cosmos_predict2_2b_b601_{drawer,bowl,pen}`).
- **Default optimization** (`train.py`): bf16 FSDP, global batch 128 (e.g., 4 GPUs × 32 or 8 GPUs × 16, grad accum 1), `AdamW(betas=(0.9, 0.99), eps=1e-8, weight_decay=0.1)`, peak LR 1e-4, `warmup_steps = round(max_steps * 0.05)`, `checkpoint_steps = ceil(max_steps / 4)`, grad clip 1.0, seed 42 (all overridable via CLI).
- **Export & offline evaluation**: converts distributed DCP checkpoints into self-contained inference bundles (`model.pt`, metadata, normalization stats, T5 cache, config; optional files skipped safely if absent) with SHA-256 verification and open-loop action/future evaluation before physical execution.

## 3. Real-Robot Server / Client Runtime

- **Loopback HTTP policy server** (`serve.py`, `wire.py`): validated via `ipaddress` loopback check (host/port configured via `--host`/`--port` or `POLICY_SERVER_HOST`/`POLICY_SERVER_PORT`), 5-step denoising, 16 predicted steps / 8 executed steps. `serial` HTTP execution pauses between 8-step chunks while targeting 30 Hz intra-chunk cadence (not stutter-free continuous 30 Hz).
- **Hardened B601 client** (`run_episode_native.sh`):
  - Defaults to read-only `--preflight`; physical actuation requires both `--execute` and `--operator-authorized`. Supports `cube`, `pen`, and `drawer` (`--duration`, `--print-config`).
  - **Unified CAN lock & channel**: reads `B601_CAN_CHANNEL` and `B601_CAN_LOCK_PATH` (default `<tempdir>/rebot-b601-<channel>.lock`).
  - **Thermal envelope**: strict fail-closed **65°C** cutoff in `compat/client/feedback.py` (rejects >= 65°C, non-finite, and uint16 wraparound readings such as 6537.6°C as `MotorFeedbackError`).
  - **Smoothing defaults**: `runtime_config.py` defines `SMOOTHING_DEFAULTS` (20 / 60 / 60 / 180 deg/s & deg/s²), whereas `real_v0.example.json` configures 75 / 300 / 180 / 720 with `smooth_actions=false` (raw chunks unsmoothed by default).
  - **Fail-closed homing**: `front_home` + `native_homing` reject invalid retreats with no outward native fallback; gripper-zero stall inhibits home and raises `HardwareError`.
  - **Deterministic Robot Init perturbation**: configurable 6-axis L2 radius (0–2.0 rad code cap in `robot_init.py`; 0.5 rad demo setting), fixed `--seed` and `--variant`, and arrival tolerance/hold verification.

## 4. Real-Robot Demonstrations (Base Direct Policy, 3×)

<table width="100%">
  <tr>
    <td width="33.3%" align="center">
      <img src="../assets/cosmos_policy/cosmos_cube_to_bowl.gif" width="100%" alt="Cosmos Policy cube to bowl">
      <br><sub><b>Cube to Bowl</b> · 3×</sub>
    </td>
    <td width="33.3%" align="center">
      <img src="../assets/cosmos_policy/cosmos_pen_to_box.gif" width="100%" alt="Cosmos Policy pen to box">
      <br><sub><b>Pen to Box</b> · 3×</sub>
    </td>
    <td width="33.3%" align="center">
      <img src="../assets/cosmos_policy/cosmos_cube_into_drawer.gif" width="100%" alt="Cosmos Policy cube into top drawer">
      <br><sub><b>Cube into Top Drawer</b> · 3×</sub>
    </td>
  </tr>
</table>

### Diagnostic World-Model Future Imagination (<i>t</i>+16, does not alter actions)

<p align="center">
  <img src="../assets/cosmos_policy/cosmos_wam_future_drawer.gif" width="76%" alt="Cosmos Policy WAM future prediction">
  <br><sub><b>Diagnostic Future Prediction</b> · <i>t</i>+16 world-model rollout (visualization only)</sub>
</p>
