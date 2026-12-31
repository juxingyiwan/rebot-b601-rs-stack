[← Back to Repository Root](../README.md) · [AprilTag Alignment Tool](../tools/apriltag_camera_align/README.md)

# Hardware, Safety Lifecycle & Camera Alignment Infrastructure

Reproducible real-robot ML requires strict control over coordinate frames, homing safety, thermal protection, and camera placement across lab relocations and long experiments.

## 1. Seeed ReBot B601-RS Interface & Safety Contract

| Component | Configuration |
| --- | --- |
| Manipulator | Encoder-zeroed Seeed ReBot B601-RS (6-DoF arm + 1-DoF gripper, 7-D action), SocketCAN `can0` @ 1 Mbps |
| Teleop / Leader Arm | USB-serial ReBot 102 (`<SERIAL_PORT>`) for data collection, or isomorphic RS leader (`can1` @ 1 Mbps) for dual-CAN HIL |
| Joint Scale Convention | `q_phys = q_lerobot_cmd * [1, 1, -1, -1, -1, 1, 6]` |
| Shared `elbow_flex` Lower Limit | `-1°` in Evo-RLT (`configs/rebot_driver_limits.json`); `-2°` in uni-robot-agent and XR-Harness (`config.py`) — `shoulder_lift` and `gripper` are `-1°` across all three |
| Default MIT Arm Gains (`DEFAULT_MIT_KP`) | pan 60, lift 120, elbow 120, wflex 60, wyaw 40, wroll 40 (`DEFAULT_MIT_KD`: 3 / 10 / 10 / 5 / 4 / 4) |
| Unified CAN Lock | `B601_CAN_LOCK_PATH` env var (default `<tempdir>/rebot-b601-<channel>.lock`; per-channel derived for dual-CAN `can1` or directory) across all 4 hardware packages |
| Enabled Session Budget (`max_enabled_duration_s`) | `900.0 s` code default in uni-robot-agent & XR-Harness `config.py` (overridable per station JSON, e.g., `1800.0 s` / `3600.0 s`) |
| Forward Homing Bounds | `front_home.FORWARD_LIMIT_M = 0.5 m`, `CLEARANCE_M = 0.03 m` (fail-closed; no outward native fallback) |
| Gripper Zero Precision | `ZERO_PRECISION_DEG = 3.0°`, `MAX_REFINEMENT_S = 10.0 s` (stall inhibits home and raises `HardwareError` / `SafetyError` across Evo-RLT, uni-robot-agent, and XR-Harness) |
| Cameras | Dual/triple USB V4L2, 640×480 @ 30 FPS, MJPG (`front`/`top` fixed, `side`/`wrist` wrist-mounted, optional `front_low`; `sequential` capture for 3-cam uni-robot-agent / XR-Harness) |
| Safe Shutdown | Gripper release (if clamped; preserved on XR-Harness `return_home(gripper_completion="hold")`) → `front_home` + native homing (fault-hold on failure, never drop mid-air) → reverse-order disable → `verified_mode0` readback |

### Thermal Envelope & Authorization Matrix (Workload-Tiered)

| Package / Workload | Auto-Home | Hard Disable | Emergency / Sentinel & Auth Policy |
| --- | :---: | :---: | --- |
| **uni-robot-agent · XR-Harness** (interactive RUA) | 115°C | 125°C | 135°C native RobStride `t_mos` emergency; **never drops torque mid-air** on 115/125°C (triggers auto-home / fault-hold instead); isolates persistent RobStride uint16 `-20°C` (`6533.6°C`) firmware compat readings from `>150°C` glitches · `--allow-motion --operator-authorized` |
| **Evo-RLT** (prolonged dual-CAN HIL) | 65°C | 70°C | Conservative cap in `configs/rebot_driver_limits.json` (`disabled_startup.py` checks `< 70.0°C`, `thermal_policy.py` enforces `65.0°C` session start); isolates persistent uint16 `-20°C` (`6533.6°C`) compat readings per frame · `b601_execution_inhibit.json` + `--execute` |
| **Cosmos Policy** (short rollout client) | — | **65°C** | Strict fail-closed `MotorFeedbackError` on `>= 65°C`, `< -30°C`, non-finite, or wraparound · `--execute --operator-authorized` (`initialize_robot.py` retains torque on attended Ctrl+C handoff) |

## 2. Dual-AprilTag Fixed-Pixel 2D View Alignment (`tools/apriltag_camera_align/`)

A lightweight Flask + OpenCV + Waitress web service enabling repeatable top-camera re-framing in image space without touching robot extrinsics.

> [!NOTE]
> **Scope & limitations**: The default `--dual-image-reference` mode performs 2D fixed-pixel view alignment only — it uses no camera intrinsics, no 3D SE(3) pose recovery, and no robot hand-eye extrinsics. A real physical camera-relocation rehearsal has not yet been completed.

### Engineering Capabilities

- **Fixed-Pixel Dual-Reference Alignment**: locks two AprilTag 36h11 ID 0 corner/box references (30 mm outer black square) in raw image coordinates (cyan REF A/B), overlays live detections (orange NOW), and computes the 2D image-space baseline angle (±90°, 180°-periodic) with explicit visual turn direction.
- **2D / 3D Threshold Decoupling**: separates `--image-min-edge-px` (12.0 px default, floor 8.0 px scaled by frame size) from 3D `pose.estimate` (28.0 px), enabling small distant tags at 640×480 (~11.9 px) and 1280×720 (~23.8 px) to be recorded reliably, with 2× bicubic fallback when native decoding finds fewer than two tags at <= 960 width.
- **Runtime Resolution Switching** (`/api/action/resolution`): switches presets (640×480, 1280×720, 1920×1080, 960×540, 800×600) or custom integer dimensions while isolating both reference and intrinsics files per resolution (`*_WxH.json`).
- **Partial-Tag Tracking & Manual Fallback**: white-border padding for edge-adjacent tags, up to 2 s optical-flow continuation with round-trip consistency checks when corners temporarily occlude, `geometry` mode-switch history reset, and manual drag-box reference fallback.
- **Atomic Backup & Safe Snapshots**: `reference_history.py` byte-copies existing references into timestamped history with rollback on write failure; dual-PNG snapshot export (`raw.png` + `with_reference.png` + `metadata.json` + ZIP) never mutates baselines.
- **On-Demand Camera Ownership**: boots in `--start-paused` mode so it never steals V4L2 devices from active policy/recording processes.

### Verified Test Coverage

- **130 pytest tests passing** (synthetic images and mocked devices — zero physical camera opened during CI).
- Headless browser DOM/JS validation verified resolution switching, snapshot export, same-origin/token guards, and paused startup.
- See [`tools/apriltag_camera_align/README.md`](../tools/apriltag_camera_align/README.md) for package layout and verification status.
