[← Back to Repository Root](../README.md) · [中文首页](../README.zh-CN.md)

# System Architecture

This repository consolidates seven complementary robotics and embodied-AI engineering tracks deployed on the encoder-zeroed **Seeed ReBot B601-RS** (6-DoF arm + 1-DoF gripper, 7-D action). The stack connects Robot-Use Agent (RUA) frameworks (uni-robot-agent and XR-Harness), iterative offline-to-online HIL-RL (Evo-RLT), world action models (Cosmos Policy and FastWAM), and VLA fine-tuning (Wall-OSS-0.5) over one shared hardware and safety base.

## End-to-End Stack Overview

```mermaid
flowchart TB
    classDef hw fill:#0f766e14,stroke:#0f766e,stroke-width:1.5px
    classDef data fill:#1d4ed814,stroke:#1d4ed8,stroke-width:1.5px
    classDef paradigm fill:#6366f114,stroke:#6366f1,stroke-width:1.5px
    classDef safe fill:#b4530914,stroke:#b45309,stroke-width:1.5px

    subgraph HW["1 · Hardware & Perception Base"]
        CAN["SocketCAN (can0 · 1 Mbps)<br/>Dual-CAN leader (can1) for HIL"]
        CAM["V4L2 USB Cameras<br/>front / side / front_low @ 30 Hz"]
        TAG["Dual-AprilTag 2D Alignment<br/>tools/apriltag_camera_align/"]
    end

    subgraph DATA["2 · Data & Coordinate Contract"]
        LR["LeRobot v3.0 (30 Hz)<br/>state[7] · action[7] · scaled cmd"]
        REL["Chunk-Anchor Relative Action<br/>6-DoF delta + abs gripper"]
        EED["Base-Frame 7-D EE-Delta<br/>Live measured FK anchor"]
    end

    subgraph PARADIGMS["3 · Real-Robot Paradigms"]
        RUA["uni-robot-agent (3-Process)<br/>VLM + optional Wall-OSS-0.5 Actor"]
        XRH["XR-Harness (RAP v3 gRPC)<br/>VLM + local SAM3 · snapshot_read"]
        RLT["Evo-RLT (Iterative HIL-RL)<br/>pi0.5 / Wall-OSS-0.5 + Chunk AC"]
        CP["Cosmos Policy (Base Direct)<br/>Cosmos-Predict2-2B · 16×7 HTTP"]
        FW["FastWAM (Base Direct)<br/>Wan2.2-TI2V-5B + ActionDiT"]
        WX["Wall-OSS-0.5 (VLA SFT)<br/>Flow RTC · LIBERO / RoboTwin"]
    end

    subgraph SAFE["4 · Safety Lifecycle Convergence"]
        LOCK["Unified CAN Lock<br/>B601_CAN_LOCK_PATH · explicit flags"]
        THERM["Tiered ThermalGuard<br/>65°C · 65/70°C · 115/125/135°C"]
        HOME["Fail-Closed Homing<br/>front_home · stall abort · mode=0"]
    end

    HW --> DATA
    LR --> WX
    LR --> REL --> RLT
    LR --> EED --> FW
    LR --> CP
    CAN --> RUA
    CAN --> XRH
    CAM --> RUA
    CAM --> XRH
    TAG -.-> CAM
    RUA --> SAFE
    XRH --> SAFE
    RLT --> SAFE
    CP --> SAFE
    FW --> SAFE
    WX --> SAFE

    class CAN,CAM,TAG hw
    class LR,REL,EED data
    class RUA,XRH,RLT,CP,FW,WX paradigm
    class LOCK,THERM,HOME safe
```

## Shared 6-DoF Arm + 1-DoF Gripper Contract

| Property | Specification |
| --- | --- |
| Manipulator | Seeed ReBot B601-RS (6 revolute arm joints + 1 gripper, 7-D action) |
| Joint Order | `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_yaw`, `wrist_roll`, `gripper` |
| Driver Scale / Direction | `q_phys = q_lerobot_cmd * [1, 1, -1, -1, -1, 1, 6]` |
| Bus | Linux SocketCAN, `can0` (follower) / `can1` (isomorphic RS leader for dual-CAN HIL), 1 Mbps |
| Vision | Dual/triple USB V4L2 RGB cameras, 640×480 @ 30 FPS, MJPG (`side` = wrist camera) |
| Control Rate | 30 Hz nominal intra-chunk cadence (effective closed-loop depends on inference mode) |
| Dataset Baseline | LeRobot v3.0 (`observation.state[7]`, `action[7]`, RGB streams) |

## Action Representations Across Tracks

| Track | Backbone | Action Representation | Chunk / Execution Mode | Key Alignment Mechanism |
| --- | --- | --- | --- | --- |
| **uni-robot-agent** | VLM planner + optional Wall-OSS-0.5 Actor | Direct IK/SLERP primitives; optional `rebot_b601_joint` chunks | 3-process isolation, 30 Hz | `deferred_step_observation` (capture once per chunk boundary) |
| **XR-Harness** | VLM planner + local SAM3 + RAP v3 gRPC | `move_eef` / `move_joints` / `gripper` (`xyz_xyzw`) | Single-process gRPC, 30 Hz | `snapshot_read=True` + lazy `MetaPathFinder` atomic patch |
| **Evo-RLT (Cube2Box)** | pi0.5 + RL-Token Encoder + Chunk AC | 7-D normalized joint chunk (`chunk_length=10`) | `rtc=true` + `defer_encoding` | `beta=0.3`, 50:50 offline/online mix, clean restart |
| **Evo-RLT (ScrewBulb)** | Wall-OSS-0.5 + Chunk AC | 6-D chunk-anchor relative arm + abs gripper | `chunk_size=32`, `rtc=false` (~11.4 Hz closed-loop) | In-memory quantile stats + unconditional lazy tokenizer |
| **Cosmos Policy (Base Direct Policy)** | Cosmos-Predict2-2B | 7-D joint chunk (16×7, min/max [-1, 1]) | 16 pred / 8 exec, 5-step denoise (`serial` HTTP pauses) | Loopback HTTP split + `front_home` + active gripper-zero |
| **FastWAM** | Wan2.2-TI2V-5B + ActionDiT MoT | 7-D base-frame EE-delta (`dp`, `dr`, `gripper`) | 32 pred, direct policy / Guided RTC | Fresh measured-feedback FK anchor per decoded action |
| **Wall-X** | Qwen2.5-VL-3B + MoE Flow Matching (Wall-OSS-0.5) | 7-D joint (absolute or delta) padded to 26-D | 32 pred, Flow RTC | Flow RTC real-time chunking & B601 adapter |

## Cross-Paradigm Trade-Offs (Light-Bulb Unscrewing)

Measured on the same encoder-zeroed Seeed ReBot B601-RS platform without API pricing assumptions:

| Method | Task & Data | Success | Episode Time | Compute & Overhead |
| --- | --- | :---: | :---: | --- |
| **Wall-OSS-0.5**<br>VLA (SFT) | Unscrew to table (<i>n</i>=10)<br>50 demos (47k frames) | **80%**<br>(8/10) | **~40–47 s**<br>30 Hz loop | Train: 3× A800 × 17.1 h (~51.4 GPU·h)<br>Infer: 1× RTX 3090 (0 API tokens) |
| **Evo-RLT**<br>HIL-RL | Unscrew to table (<i>n</i>=10, pilot)<br>Reuse 50 + 10 HIL eps | **100%**<br>(10/10, 0%-HIL*) | **~48 s**<br>~11.4 Hz closed-loop† | Post-train: 1× RTX 3090 (~4.4 h)<br>Infer: 1× RTX 3090 (0 API tokens) |
| **uni-robot-agent**<br>RUA (Direct) | Drop-free into box (<i>n</i>=3)<br>0 demos (`clean`) | **3/3**<br>(pilot) | **19.2 min**<br>929 s / 207 s‡ | Train: 0<br>Infer: **4.93M** tok/run (97.7% cache) |
| **XR-Harness**<br>RUA (Direct + SAM3) | Drop-free into box (<i>n</i>=3)<br>0 demos (`clean`) | **3/3**<br>(pilot) | **13.5 min**<br>546 s / 261 s‡ | Train: 0<br>Infer: **3.21M** tok/run (96.2% cache) |

**Key trade-offs:**
- **Local VLA vs. HIL-RL**: Wall-OSS-0.5 is fastest (~40–47 s) and glare-robust with zero API tokens, while Evo-RLT adds 10 HIL episodes to lift autonomous eval 8/10 → 10/10 (pilot lacks HIL-DAgger baseline and post-RLT torque logs).
- **Zero-demo RUA**: both tracks solve the harder composite bulb-to-box task with 0 robot demos; pairing the same VLM with local SAM3 in XR-Harness cuts tokens **-35%**, model time **-41%**, wall time **-30%**, and requests -20%.

<sub>* Evo-RLT reports 0%-HIL fully autonomous evaluation after offline iterative re-training (<code>model_updates_during_recording=False</code>; Stage 4 is pure offline Chunk AC). † 30 Hz intra-chunk cadence, <code>rtc=false</code> (~560 ms sync forward &gt; 333 ms 10-step chunk). ‡ Model / tool time breakdown; both RUA tracks share the same frontier VLM backbone and reasoning configuration (model identifier redacted), and XR-Harness additionally calls a local SAM3 segmentation service. uni-robot-agent 19.2 min is the mean of the Dec 31 paired batch (16.00 / 20.85 / 20.70 min).</sub>

> [!NOTE]
> This complementary speed/cost-vs-generalization frontier motivates future hybrid work pairing a zero-demo VLM planner for long-horizon sequencing and recovery with local 30 Hz VLA/RLT skills (smoke-tested on uni-robot-agent `clean_hybrid` for 15.3 s; end-to-end hybrid task evaluation pending).

## Process & Safety Isolation Principles

1. **Hardware Ownership**: Only one process holds `can0` and USB cameras at a time, guarded by the unified `B601_CAN_LOCK_PATH` file lock (default `<tempdir>/rebot-b601-<channel>.lock`) and explicit `--probe` / `--preflight` vs. `--allow-motion --operator-authorized` / `--execute --operator-authorized` flags.
2. **Inference Decoupling**: In uni-robot-agent, the optional Wall-OSS-0.5 Actor server runs in an isolated PyTorch process with zero `evo_rlt` / `lerobot` dependency and SHA-256 checkpoint validation.
3. **Workload-Tiered Thermal & Tracking Protection**: Continuous motor telemetry enforces tiered thermal envelopes (65°C Cosmos, 65/70°C Evo-RLT, 115/125/135°C uni-robot-agent / XR-Harness), filters RobStride 6533.6°C sentinel spikes in Evo-RLT / uni-robot-agent / XR-Harness, fails closed on `front_home` or gripper-zero stall, and validates `mode=0` disable after controlled homing.
4. **Homing Geometry**: Forward-swept homing (`front_home`) constrains TCP motion ahead of obstacles with no fallback to native outward homing, and dual-CAN HIL clamps leader alignment via `leader_table_safe_target(..., min_z_m=0.055)` to prevent table collisions.
