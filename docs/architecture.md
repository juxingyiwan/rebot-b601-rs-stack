[← Back to Repository Root](../README.md) · [中文首页](../README.zh-CN.md)

# System Architecture

This repository consolidates **seven** complementary robotics / embodied-AI engineering tracks deployed on the encoder-zeroed **Seeed ReBot B601-RS** (**6-DoF arm + 1-DoF gripper, 7-D action**). The stack progresses from hardware/perception primitives and VLA fine-tuning up to iterative offline-to-online HIL-RL (**Evo-RLT**), **Robot-Use Agent (RUA)** frameworks (**`uni-robot-agent`** & **`XR-Harness`**), and world action models (**Cosmos Policy** & **FastWAM**).

## End-to-End Stack Overview

```mermaid
flowchart TB
    subgraph HW["Hardware & Reproducibility Layer"]
        CAN["SocketCAN (can0 @ 1 Mbps)<br/>Dual-CAN Leader (can1) for HIL"]
        CAM["V4L2 USB Cameras<br/>front / side (wrist) / front_low (640x480 @ 30Hz)"]
        TAG["Dual-AprilTag 2D View Alignment<br/>tools/apriltag_camera_align/"]
        SAFE["Safety Lifecycle<br/>ThermalGuard · TrackingGovernor · Safe Homing · verified_mode0"]
    end

    subgraph DATA["Data & Coordinate Contract"]
        LR["LeRobot v3.0 (30 Hz)<br/>observation.state[7] · action[7]<br/>q_phys = q_lerobot_cmd * [1,1,-1,-1,-1,1,6]"]
        REL["Chunk-Anchor Relative Action<br/>(6-DoF delta + abs gripper)"]
        EED["Base-Frame 7-D EE-Delta<br/>(URDF FK anchored)"]
    end

    subgraph TRAIN["Training & Offline Evaluation (Multi-GPU)"]
        WX["Wall-X / Wall-OSS-0.5<br/>Flow RTC · Long-Horizon Bulb<br/>LIBERO 98.2% · RoboTwin 5-task 78.0%/86.6%"]
        FW["FastWAM (Wan2.2-TI2V-5B + ActionDiT)<br/>Base Direct Policy · Guided RTC · 432 CPU Tests"]
        CP["Cosmos Policy (Cosmos-Predict2-2B)<br/>Base Direct Policy · 16x7 · 5-Step · HTTP Split"]
        SFT["Evo-RLT Stage 1 SFT<br/>pi0.5 (Cube2Box) / Wall-OSS-0.5 (ScrewBulb)"]
    end

    subgraph FRONTIER["Frontier Real-Robot Paradigms"]
        RLT["Evo-RLT Iterative HIL-RL (0%-HIL eval)<br/>RL-Token -> Transition Cache -> Chunk AC<br/>Cube2Box 3/10 -> 7/10 · ScrewBulb 8/10 -> 10/10 (r01, 10 HIL eps)"]
        RUA["uni-robot-agent (3-Process)<br/>VLM Planner + Optional Wall-OSS-0.5 Actor<br/>deferred_step_observation · DLS IK / SLERP"]
        XRH["XR-Harness RAP v3 Adapter (1-Process)<br/>Decoupled gRPC · SAM3 · snapshot_read<br/>0 upstream edits · atomic patch"]
    end

    HW --> DATA
    LR --> WX
    LR --> REL --> SFT
    LR --> EED --> FW
    LR --> CP
    SFT --> RLT
    WX --> RUA
    RLT --> SAFE
    RUA --> SAFE
    CP --> SAFE
    FW --> SAFE
    WX --> SAFE
    XRH --> SAFE
```

## Shared 6-DoF Arm + 1-DoF Gripper Contract

| Property | Specification |
| --- | --- |
| Manipulator | Seeed ReBot B601-RS (`6` revolute arm joints + `1` gripper, `7`-D action) |
| Joint Order | `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_yaw`, `wrist_roll`, `gripper` |
| Driver Scale / Direction | `q_phys = q_lerobot_cmd * [1, 1, -1, -1, -1, 1, 6]` |
| Bus | Linux SocketCAN, `can0` (follower) / `can1` (isomorphic RS leader for dual-CAN HIL), `1 Mbps` |
| Vision | Dual/triple USB V4L2 RGB cameras, `640×480 @ 30 FPS`, MJPG (`side` = wrist camera) |
| Control Rate | `30 Hz` nominal intra-chunk cadence (effective closed-loop depends on inference mode) |
| Dataset Baseline | LeRobot v3.0 (`observation.state[7]`, `action[7]`, RGB streams) |

## Action Representations Across Tracks

| Track | Backbone | Action Representation | Chunk / Execution Mode | Key Alignment Mechanism |
| --- | --- | --- | --- | --- |
| **Wall-X** | Qwen2.5-VL-3B + MoE Flow Matching (`Wall-OSS-0.5`) | 7-D joint (absolute or delta) padded to 26-D | `32` pred, Flow RTC | Flow RTC real-time chunking & B601 adapter |
| **FastWAM** | Wan2.2-TI2V-5B + ActionDiT MoT | 7-D base-frame EE-delta (`dp, dr, gripper`) | `32` pred, direct policy / Guided RTC | Fresh measured-feedback FK anchor per decoded action |
| **Cosmos Policy (Base Direct Policy)** | `Cosmos-Predict2-2B` | 7-D joint chunk (`16×7`, min/max `[-1, 1]`) | `16` pred / `8` exec, `5`-step denoise (`serial` HTTP pauses) | Loopback HTTP server/client + `front_home` + active gripper-zero |
| **Evo-RLT (`Cube2Box`)** | `pi0.5` + RL-Token Encoder + Chunk AC | 7-D normalized joint chunk (`chunk_length=10`) | `rtc=true` + `defer_encoding` | Official `beta=0.3`, `50:50` offline/online mix, clean warm-start |
| **Evo-RLT (`ScrewBulb`)** | `Wall-OSS-0.5` + Chunk AC | 6-D chunk-anchor relative arm + abs gripper | `chunk_size=32`, **`rtc=false`** (`~11.4 Hz` closed-loop) | Zero-disk-mutation in-memory `q01/q99` stats + lazy tokenizer |
| **`uni-robot-agent`** | VLM Planner + optional `Wall-OSS-0.5` Actor | Direct IK/SLERP primitives; optional `rebot_b601_joint` chunks | 3-process isolation, `30 Hz` | `deferred_step_observation` (capture once per chunk boundary) |
| **`XR-Harness`** | VLM Planner + local `SAM3` + decoupled RAP v3 gRPC | `move_eef` / `move_joints` / `gripper` (`xyz_xyzw`) | Single-process gRPC, `30 Hz` | `snapshot_read=True` + lazy `MetaPathFinder` atomic patch |

## Cross-Paradigm Trade-Offs (Light-Bulb Unscrewing)

Measured on the same encoder-zeroed **Seeed ReBot B601-RS** platform without API pricing assumptions:

| Paradigm / Method | Task Scope | Data | Success | Episode Time (Model / Tool) | Training Compute / Inference Overhead | Engineering Trade-off |
| --- | --- | :---: | :---: | :---: | --- | --- |
| **VLA (SFT)** — `Wall-OSS-0.5` | Unscrew & place on table (`n=10`) | `50` demos (`47k` frames) | **`80%`** (`8/10`) | **`~40–47 s`** (`30 Hz`) | Train: `3× A800 × 17.1 h` (`~51.4 GPU·h`) · Infer: `1× RTX 3090` (`0` API) | Fastest & glare-robust; shallow-grasp drift & torque-proxy rise |
| **VLA + Iterative HIL-RL** — `Evo-RLT` | Unscrew & place on table (`n=10`, pilot) | Reuse `50` + **`10` HIL** | **`100%`** (`10/10`, `0%`-HIL*) | **`~48 s`** (`30 Hz` intra-chunk / `~11.4 Hz` closed-loop, `rtc=false`) | Post-train: `1× RTX 3090 ~4.4 h` · Infer: `1× RTX 3090` (`0` API) | Local zero-token execution; pilot lacks HIL-DAgger baseline & post-RLT torque log |
| **RUA** — `uni-robot-agent` *(Direct)* | Unscrew drop-free & place in black box (`n=3`) | **`0` demos** (Direct `clean`) | **`3/3 (pilot)`** | **`19.2 min`** (`929 s` / `207 s`) | Train: `0` · Infer: **`4.93M` tok/run** (cache **`97.7%`**) | Zero-demo composite task; VLM reasoning dominates latency |
| **RUA** — `XR-Harness` *(Direct + SAM3)* | Unscrew drop-free & place in black box (`n=3`) | **`0` demos** (Direct `clean`) | **`3/3 (pilot)`** | **`13.5 min`** (`546 s` / `261 s`) | Train: `0` · Infer: **`3.21M` tok/run** (cache **`96.2%`**) | Same VLM + local `SAM3`: **`-35%` tokens, `-41%` model time, `-30%` wall time, `-20%` reqs** |

<sub>* <code>Evo-RLT</code> reports <strong><code>0%</code>-HIL autonomous evaluation</strong> after offline iterative re-training (<code>model_updates_during_recording=False</code>; Stage 4 is pure offline Chunk AC). Both RUA tracks share the same frontier VLM backbone and reasoning configuration (model identifier redacted); <code>XR-Harness</code> additionally calls a local <code>SAM3</code> segmentation service.</sub>

This complementary speed/cost-vs-generalization frontier motivates future **Hybrid** work: pairing a zero-demo VLM planner for long-horizon sequencing and recovery with local `30 Hz` VLA/RLT execution skills (smoke-tested on `uni-robot-agent` `clean_hybrid` for `15.3 s`; end-to-end hybrid task evaluation pending).

## Process & Safety Isolation Principles

1. **Hardware Ownership**: Only one process holds `can0` and USB cameras at a time, guarded by the unified `B601_CAN_LOCK_PATH` file lock (default `<tempdir>/rebot-b601-<channel>.lock`) and explicit `--probe` / `--preflight` vs `--allow-motion --operator-authorized` / `--execute --operator-authorized` flags.
2. **Inference Decoupling**: In `uni-robot-agent`, the optional `Wall-OSS-0.5` Actor server runs in an isolated PyTorch process with zero `evo_rlt` / `lerobot` dependency and SHA-256 checkpoint validation.
3. **Workload-Tiered Thermal & Tracking Protection**: Continuous motor telemetry enforces workload-tiered thermal envelopes (`65°C` Cosmos, `65/70°C` Evo-RLT, `115/125/135°C` `uni-robot-agent` / `XR-Harness`), filters RobStride `6533.6°C` sentinel spikes, fails closed on `front_home` or gripper-zero stall, and validates `mode=0` disable after controlled homing.
4. **Homing Geometry**: Forward-swept homing (`front_home`) constrains TCP motion ahead of obstacles with no fallback to native outward homing, and dual-CAN HIL clamps leader alignment via `leader_table_safe_target(..., min_z_m=0.055)` to prevent table collisions.
