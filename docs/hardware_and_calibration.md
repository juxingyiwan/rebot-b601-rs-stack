[← Back to Repository Root](../README.md) · [AprilTag Alignment Tool](../tools/apriltag_camera_align/README.md)

# Hardware, Safety Lifecycle & Camera Alignment Infrastructure

Reproducible real-robot ML requires strict control over coordinate frames, homing safety, thermal protection, and camera placement across lab relocations and long experiments.

---

## 1. Seeed ReBot B601-RS Interface & Safety Contract

| Component | Configuration |
| --- | --- |
| Manipulator | Seeed B601-RS (6 arm joints + 1 gripper), SocketCAN `can0` @ `1 Mbps` |
| Dual-CAN Teleop (HIL) | ReBot 102 / isomorphic leader arm on `can1` @ `1 Mbps` |
| Joint Scale Vector | `raw * [1, 1, -1, -1, -1, 1, 6]` |
| Forward Homing Bounds | `front_home.FORWARD_LIMIT_M = 0.5 m`, `CLEARANCE_M = 0.03 m` |
| Gripper Zero Precision | `ZERO_PRECISION_DEG = 3.0°`, `MAX_REFINEMENT_S = 10.0 s` |
| Cameras | Dual/triple USB V4L2, `640×480 @ 30 FPS`, MJPG (`sequential` capture for 3-cam RUA) |
| Safe Shutdown | Gripper release (if clamped) → `front_home` + native homing → reverse-order disable → **`verified_mode0`** readback |

---

## 2. Dual-AprilTag Fixed-Reference Camera Pose Recovery (`tools/apriltag_camera_align/`)

A lightweight Flask + OpenCV + Waitress web service enabling repeatable top-camera re-alignment without re-calibrating extrinsics every time a mount shifts or the lab relocates.

### Engineering Capabilities

- **Fixed-Pixel Dual-Reference Alignment**: locks two AprilTag `36h11` ID 0 corner/box references in raw image coordinates (cyan `REF A/B`), overlays live detections (orange `NOW`), and computes 2D in-plane roll deviation (`±90°`, `180°`-periodic) with explicit visual guidance.
- **2D / 3D Threshold Decoupling**: separates `--image-min-edge-px` (`12.0 px` default, floor `8.0 px` scaled by frame size) from 3D `pose.estimate` (`28.0 px`), enabling small distant tags at `640×480` (`~11.9 px`) and `1280×720` (`~23.8 px`) to be recorded reliably, with `2×` bicubic fallback when native decoding finds fewer than two tags at `≤ 960` width.
- **Runtime Resolution Switching (`/api/action/resolution`)**: switches presets (`640×480`, `1280×720`, `1920×1080`, `960×540`, `800×600`) or custom integer dimensions while isolating reference files per resolution (`*_WxH.json`).
- **Partial-Tag Tracking & Manual Fallback**: white-border padding for edge-adjacent tags, up to `2 s` optical-flow continuation with round-trip consistency checks when corners temporarily occlude, and manual drag-box reference fallback.
- **Atomic Backup & Safe Snapshots**: `reference_history.py` byte-copies existing references into timestamped history with rollback on write failure; dual-PNG snapshot export (`raw.png` + `with_reference.png` + `metadata.json` + ZIP) never mutates baselines.
- **On-Demand Camera Ownership**: boots in `--start-paused` mode so it never steals V4L2 devices from active policy/recording processes.

### Verified Test Coverage

- **`128` pytest tests passing** (synthetic images and mocked devices — zero physical camera opened during CI).
- Headless browser DOM/JS validation verified resolution switching, snapshot export, same-origin/token guards, and paused startup.
- See [`tools/apriltag_camera_align/README.md`](../tools/apriltag_camera_align/README.md) for package layout and verification status.
