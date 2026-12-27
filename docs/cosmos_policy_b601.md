[← Back to Repository Root](../README.md) · [Package README](../wam/B601_RS_over_Cosmos-Policy/README.md)

# Cosmos Policy × ReBot B601-RS (Pure Real-Robot Adaptation)

Pure **Seeed ReBot B601-RS** real-robot adaptation built on [`NVlabs/cosmos-policy`](https://github.com/NVlabs/cosmos-policy) (`18a2acc`). All unrelated experimental modules and simulation research branches are intentionally excluded — this track covers end-to-end B601-RS data preparation, `Cosmos-Predict2-2B` distributed fine-tuning, bundle export, offline evaluation, and hardened real-robot deployment.

---

## 1. Model & Data Contract

| Property | Specification |
| --- | --- |
| Backbone | `Cosmos-Predict2-2B` (policy + world-dynamics joint training) |
| Cameras | `observation.images.front` → `primary`, `observation.images.side` → `wrist` (`224×224` RGB) |
| State / Action | `7`-DoF joint space preserved at recording order/sign/scale; `min/max` normalized to `[-1, 1]` |
| Action Horizon | `16×7` chunks using true `t+16` future observations (no fabricated tail frames) |
| Language Conditioning | Per-task cached T5 text embeddings |
| Source Frequency | `30 Hz` LeRobot v3.0 (model `fps` condition retained at pretrained `16`) |

### Verified Tabletop Datasets

| Task Key | Instruction / Task | Episodes | Raw Frames |
| --- | --- | :---: | :---: |
| `drawer` | Grasp cube into closed top drawer | `100` | `49,907` |
| `bowl` | `Grasp the cube to the bowl` | `50` | `19,075` |
| `pen` | Grasp pen into box | `50` | `16,991` |

---

## 2. Distributed Fine-Tuning & Bundle Export

- **Training entry**: `cosmos_policy.experiments.robot.b601.train` registering `cosmos_predict2_2b_b601_finetune` (with per-task defaults `cosmos_predict2_2b_b601_{drawer,bowl,pen}`).
- **Default optimization**: `bf16` FSDP, global batch `128` (e.g., `4` GPUs × `32` or `8` GPUs × `16`, grad accum `1`), `AdamW(betas=(0.9, 0.99), eps=1e-8, weight_decay=0.1)`, peak LR `1e-4`, warmup `1,000` steps, grad clip `1.0`, seed `42`, checkpoint interval `2,000` steps.
- **Export & offline evaluation**: converts distributed DCP checkpoints into self-contained inference bundles (`model.pt`, metadata, normalization stats, T5 cache, config) with SHA-256 verification and open-loop action/future evaluation before physical execution.

---

## 3. Real-Robot Server / Client Runtime

- **Loopback / tunneled HTTP policy server** (`serve.py`, `wire.py`): default port `8777`, `5`-step denoising, `16` predicted steps / `8` executed steps @ `30 Hz` native control (no smoothing interpolation by default).
- **Hardened B601 client** (`run_episode_native.sh`):
  - Single unified task entry supporting `cube`, `pen`, and `drawer` (`--duration`, `--preflight`, `--print-config`).
  - **Forward-constrained homing**: `front_home` + `NativeHome` sweep synced across the B601 hardware stack.
  - **Active gripper-zero refinement**: stalls aborted safely with diagnostics preserved.
  - **Deterministic `Robot Init` perturbation**: configurable 6-axis L2 radius (`0..0.5 rad`), fixed `--seed` and `--variant`, and arrival tolerance/hold verification for reproducible case comparisons.

---

## 4. Real-Robot Demonstrations (Pure B601-RS, `3×`)

| `Grasp the cube to the bowl` | `Grasp the pen to the box` | `Grasp the cube into the closed top drawer` |
| :---: | :---: | :---: |
| ![Cosmos Policy cube to bowl](../assets/cosmos_policy/cosmos_cube_to_bowl.gif) | ![Cosmos Policy pen to box](../assets/cosmos_policy/cosmos_pen_to_box.gif) | ![Cosmos Policy cube into drawer](../assets/cosmos_policy/cosmos_cube_into_drawer.gif) |

### World-Model Future Imagination (`t+16`, `Robot Init`)

![Cosmos Policy WAM future prediction](../assets/cosmos_policy/cosmos_wam_future_drawer.gif)
