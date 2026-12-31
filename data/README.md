[← Back to Repository Root](../README.md) · [Hardware & Calibration Guide](../docs/hardware_and_calibration.md)

# Shared Data & Hardware Contract (`data/`)

All packages in this repository share a common encoder-zeroed **Seeed ReBot B601-RS** (**6-DoF arm + 1-DoF gripper, 7-D action**) hardware and **LeRobot v3.0** dataset baseline. Concrete datasets are stored externally and never committed here.

## 0. Hardware Driver Prerequisites

All physical real-robot packages (`Evo-RLT`, `uni-robot-agent`, `XR-Harness`, `Cosmos Policy`) depend on the Seeed ReBot B601-RS LeRobot driver plugin:

- **Driver package**: `lerobot_robot_seeed_b601` (`MIT`, from [`Seeed-Projects/reBot-DevArm`](https://github.com/Seeed-Projects/reBot-DevArm); pulls `lerobot`, `motorbridge`, and `python-can`).
- **Linux SocketCAN setup** (required before any real-robot run; never needed for offline tests):

```bash
sudo ip link set can0 type can bitrate 1000000
sudo ip link set can0 up
# Dual-CAN HIL (Evo-RLT isomorphic RS leader arm):
# sudo ip link set can1 type can bitrate 1000000 && sudo ip link set can1 up
```

**Unified CAN lock**: all four hardware packages coordinate exclusive CAN access through `B601_CAN_LOCK_PATH` (when unset, dynamically resolved in Python via `<tempdir>/rebot-b601-<channel>.lock`).

**Workload-tiered thermal envelopes**: `lerobot_robot_seeed_b601` (`config_seeed_b601_rs_follower.py`) exposes native RobStride MOSFET (`t_mos`) thresholds of `115°C` alarm / `125°C` overheat / `135°C` emergency disable, which **`uni-robot-agent`** and **`XR-Harness`** use as defaults (`startup_max_c=115.0`, `auto_home_c=115.0`, `hard_disable_c=125.0`). **`Evo-RLT`** enforces a conservative prolonged-HIL envelope (`65.0°C` auto-home / `70.0°C` hard limit in `configs/rebot_driver_limits.json`; single-frame `6533.6°C` RobStride sentinel filtered), and **`Cosmos Policy`** uses a strict fail-closed **`65.0°C`** cutoff (`compat/client/feedback.py`, rejecting `>= 65°C`, non-finite, and uint16 wraparound readings as `MotorFeedbackError`).

## 1. Hardware Interface Baseline

| Component | Default Specification | Notes |
| --- | --- | --- |
| Follower Arm | Seeed ReBot B601-RS (`6` arm joints + `1` gripper) | `q_phys = q_lerobot_cmd * [1, 1, -1, -1, -1, 1, 6]` |
| SocketCAN | `can0` @ `1 Mbps` | Dual-CAN HIL isomorphic RS leader arm uses `can1` @ `1 Mbps` |
| Leader Arm (Collection) | USB-serial `ReBot 102` (`<SERIAL_PORT>`) or isomorphic RS leader (`can1`) | Needed only for teleoperation / HIL collection |
| USB Cameras | `640×480 @ 30 FPS`, MJPG (V4L2) | `front`/`top` (fixed) + `side`/`wrist` (wrist-mounted) (+ optional `front_low` for `uni-robot-agent` & `XR-Harness`) |

## 2. Joint Ordering

`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_yaw`, `wrist_roll`, `gripper`

## 3. LeRobot v3.0 Schema

| Field | Shape / Rate | Description |
| --- | --- | --- |
| `observation.state` | `float32[7]` @ `30 Hz` | 6 arm joint angles + 1 gripper state |
| `action` | `float32[7]` @ `30 Hz` | 7-D target command (joint or adapted representation) |
| `observation.images.front` / `top` | `640×480 @ 30 FPS` | Fixed third-person camera view |
| `observation.images.side` / `wrist` | `640×480 @ 30 FPS` | Wrist-mounted camera view (`side` alias used in B601-RS recordings) |

## 4. Collection & Alignment Checklist

1. Complete encoder-zero verification and lock physical camera positions (or align with [`tools/apriltag_camera_align/`](../tools/apriltag_camera_align/README.md) fixed-pixel 2D view alignment).
2. Keep gripper pads and zero offsets fixed across SFT, RL-Token, Offline AC, and Online HIL stages (or explicitly set `apply_zero_offset: false` per task).
3. Use synchronized `safe_zero` / `front_home` homing between episodes and verify `INSTRUCTION` strings match exactly between training and deployment.
4. Keep raw datasets on disk immutable when computing derived representations (e.g., chunk-anchor relative actions in Evo-RLT or base-frame EE-delta bundles in FastWAM).
