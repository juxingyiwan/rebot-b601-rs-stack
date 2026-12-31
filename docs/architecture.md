[← Back to Repository Root](../README.md) · [中文首页](../README.zh-CN.md)

# System Architecture

This repository consolidates six complementary robotics / embodied-AI engineering tracks deployed on the **Seeed ReBot B601-RS** 7-DoF manipulator (6 arm joints + 1 gripper). The stack progresses from calibrated hardware/perception primitives and VLA fine-tuning up to real-robot online RL (**Evo-RLT**), hybrid embodied agents (**uni-robot-agent**), and world action models (**Cosmos Policy** & **FastWAM**).

## End-to-End Stack Overview

```mermaid
flowchart TB
    subgraph HW["Hardware & Reproducibility Layer"]
        CAN["SocketCAN (can0 @ 1 Mbps)<br/>Dual-CAN Leader (can1) for HIL"]
        CAM["V4L2 USB Cameras<br/>front / side / front_low (640x480 @ 30Hz)"]
        TAG["Dual-AprilTag Camera Alignment<br/>tools/apriltag_camera_align/"]
        SAFE["Safety Lifecycle<br/>ThermalGuard · TrackingGovernor · Safe Homing · verified_mode0"]
    end

    subgraph DATA["Data & Coordinate Contract"]
        LR["LeRobot v3.0 (30 Hz)<br/>observation.state[7] · action[7]<br/>scale=[1,1,-1,-1,-1,1,6]"]
        REL["Chunk-Anchor Relative Action<br/>(6-DoF delta + abs gripper)"]
        EED["Base-Frame 7-D EE-Delta<br/>(URDF FK anchored)"]
    end

    subgraph TRAIN["Training & Offline Evaluation (Multi-GPU)"]
        WX["Wall-X / Wall-OSS-0.5<br/>Flow RTC · Long-Horizon Bulb<br/>LIBERO 98.2% · RoboTwin 78.0%/86.6%"]
        FW["FastWAM (Wan2.2-TI2V-5B + ActionDiT)<br/>Guided RTC · 432 CPU Tests"]
        CP["Cosmos Policy (Cosmos-Predict2-2B)<br/>Pure B601 · 16x7 · 5-Step · HTTP Split"]
        SFT["Evo-RLT Stage 1 SFT<br/>pi0.5 (Cube2Box) / Wall-OSS-0.5 (ScrewBulb)"]
    end

    subgraph FRONTIER["Frontier Real-Robot Paradigms"]
        RLT["Evo-RLT Online HIL RL<br/>RL-Token -> Transition Cache -> Chunk AC<br/>Cube2Box 3/10 -> 7/10 · ScrewBulb 8/10 (SFT) -> 10/10 (r01, 10 eps)"]
        RUA["uni-robot-agent Hybrid Agent (3-Process)<br/>VLM Planner + Standalone Wall-OSS-0.5 Actor<br/>deferred_step_observation · DLS IK / SLERP"]
        XRH["XR-Harness RAP v3 Adapter (1-Process)<br/>Decoupled gRPC :50056 · snapshot_read<br/>0 upstream edits · atomic patch"]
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

## Shared 7-DoF Robot Contract

| Property | Specification |
| --- | --- |
| Manipulator | Seeed ReBot B601-RS (`6` revolute arm joints + `1` gripper) |
| Joint Order | `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_yaw`, `wrist_roll`, `gripper` |
| Driver Scale / Direction | `[1, 1, -1, -1, -1, 1, 6]` (motor raw command = physical angle / scale) |
| Bus | Linux SocketCAN, `can0` (follower) / `can1` (leader for dual-CAN HIL), `1 Mbps` |
| Vision | Dual/triple USB V4L2 RGB cameras, `640×480 @ 30 FPS`, MJPG |
| Control Rate | `30 Hz` nominal loop |
| Dataset Baseline | LeRobot v3.0 (`observation.state[7]`, `action[7]`, RGB streams) |

## Action Representations Across Tracks

| Track | Backbone | Action Representation | Chunk / Execution Mode | Key Alignment Mechanism |
| --- | --- | --- | --- | --- |
| **Wall-X** | Qwen2.5-VL-3B + MoE Flow Matching (`Wall-OSS-0.5`) | 7-D joint (absolute or delta) padded to 26-D | `32` pred, Flow RTC | Flow RTC real-time chunking & B601 7-DoF deployment adapter |
| **FastWAM** | Wan2.2-TI2V-5B + ActionDiT MoT | 7-D base-frame EE-delta (`dp, dr, gripper`) | `32` pred, sync / Guided RTC | Fresh measured-feedback FK anchor per decoded action |
| **Cosmos Policy (Pure B601)** | `Cosmos-Predict2-2B` | 7-D joint chunk (`16×7`, min/max `[-1, 1]`) | `16` pred / `8` exec, `5`-step denoise | Loopback HTTP server/client + `front_home` + active gripper-zero |
| **Evo-RLT (`Cube2Box`)** | `pi0.5` + RL-Token Encoder + Chunk AC | 7-D normalized joint chunk (`chunk_length=10`) | RTC enabled + `defer_encoding` | Official `beta=0.3`, `50:50` offline/online mix, clean warm-start |
| **Evo-RLT (`ScrewBulb`)** | `Wall-OSS-0.5` + Chunk AC | 6-D chunk-anchor relative arm + abs gripper | `chunk_size=32`, lazy tokenizer | Zero-disk-mutation in-memory `q01/q99` stats + RTC anchor reprojection |
| **`uni-robot-agent`** | VLM Planner + standalone `Wall-OSS-0.5` Actor | Direct IK/SLERP primitives + `rebot_b601_joint` chunks | `16` steps/chunk (max `32`), `30 Hz` | `deferred_step_observation` (capture once per chunk boundary) |
| **`XR-Harness`** | VLM Planner + SAM3 + decoupled RAP v3 gRPC | `move_eef` / `move_joints` / `gripper` (`xyz_xyzw`) | Single-process `:50056`, `30 Hz` | `snapshot_read=True` + lazy `MetaPathFinder` atomic patch |

## Cross-Paradigm Trade-Offs (Light-Bulb Unscrewing)

Measured on the same physical **Seeed ReBot B601-RS** platform without API pricing assumptions:

| Paradigm / Method | Data | Success | Episode Time | Training Compute / Inference Overhead | Engineering Trade-off |
| --- | :---: | :---: | :---: | --- | --- |
| **VLA (SFT)** — `Wall-OSS-0.5` | `50` demos (`47k` frames) | **`80%`** (`8/10`) | **`~40–47 s`** (`30 Hz`) | Train: `3× A800 × 17.1 h` (`~51.4 GPU·h`) · Infer: `1× RTX 3090` (`0` API) | Fastest & glare-robust; shallow-grasp drift & parasitic torque risk |
| **VLA + Online RL** — `Evo-RLT` | Reuse `50` + **`10` HIL** | **`100%`** (`10/10`) | **`~48 s`** (`30 Hz`) | Post-train: `1× RTX 3090 ~4.4 h` · Infer: `1× RTX 3090` (`0` API) | `10` HIL eps eliminate tail failures with zero token cost |
| **Agentic (RUA)** — `uni-robot-agent` | **`0` demos** (Zero-shot) | **`100%`** (`3/3`*) | **`19.2 min`** (`929 s` / `207 s`) | Train: `0` · Infer: **`4.93M` tok/run** (cache **`97.7%`**) | Zero-shot composite unscrew + box place; reasoning dominates latency |
| **Agentic (RUA)** — `XR-Harness` | **`0` demos** (Zero-shot) | **`100%`** (`3/3`*) | **`13.5 min`** (`546 s` / `261 s`) | Train: `0` · Infer: **`3.21M` tok/run** (cache **`96.2%`**) | **`-35%` tokens, `-41%` model time, `-30%` wall time, `-20%` reqs** vs `uni-robot-agent` |

<sub>* VLA / RLT evaluate <em>"Unscrew the light bulb"</em> (unscrew &amp; place on table, <code>n=10</code>); both Agentic RUA tracks evaluate the extended composite task <em>"Unscrew the light bulb without letting it drop and place it inside the black rectangular box"</em> (<code>n=3</code> each, <code>6/6 = 100%</code>, combined mean <code>16.3 min</code>, <code>4.07M</code> tok/run, <code>97.1%</code> cache hit).</sub>

This complementary speed/cost-vs-generalization frontier directly motivates the **Hybrid architecture**: pairing a zero-shot VLM planner for long-horizon sequencing and recovery with local `30 Hz` VLA/RLT execution skills for fast, zero-token contact-rich control.

## Process & Safety Isolation Principles

1. **Hardware Ownership**: Only one process holds `can0` and USB cameras at a time, guarded by shared file locks and explicit `--probe` (read-only, no torque enable) vs `--allow-motion --operator-authorized` flags.
2. **Inference Decoupling**: In `uni-robot-agent`, the `Wall-OSS-0.5` Actor server runs in an isolated PyTorch process (`:18834`) with zero `evo_rlt` / `lerobot` dependency and SHA-256 checkpoint validation.
3. **Thermal & Tracking Protection**: Continuous motor telemetry guards against overheating (two-stage auto-home and hard disable), filters sentinel temperature spikes, and validates `mode=0` disable after controlled homing.
4. **Homing Geometry**: Forward-swept homing (`front_home`) constrains TCP motion ahead of obstacles, and dual-CAN HIL clamps leader alignment via `leader_table_safe_target(..., min_z_m=0.055)` to prevent table collisions.
