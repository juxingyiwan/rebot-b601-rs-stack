[← Back to Repository Root](../README.md) · [Package README](../rua/B601_RS_over_XR-Harness/README.md)

# XR-Harness × ReBot B601-RS: Decoupled RAP v3 Architecture

Built on [`X-Square-Robot/xr-harness`](https://github.com/X-Square-Robot/xr-harness) (`main` @ `4156958d`, `MIT`), this **Robot-Use Agent (RUA)** integration exposes the encoder-zeroed **Seeed ReBot B601-RS** (**6-DoF arm + 1-DoF gripper, 7-D action**) through a self-contained single-process **RAP v3 gRPC** adapter with **`0` on-disk upstream edits**.

---

## 1. Architecture Overview

```mermaid
flowchart LR
    CORE["XR-Harness Core & Brain<br/>VLM Planner + local SAM3"]
    PATCH["Runtime Alignment Hook<br/>xr_b601_platform_patch.py<br/>MetaPathFinder · native_read(exact=True)"]
    RAP["Single-Process RAP v3 Server<br/>rebot_b601_rap (gRPC)<br/>can0 + 3x V4L2 Cameras (sequential)"]

    CORE <-->|"platform_observations"| PATCH
    PATCH <-->|"RAP v3 gRPC"| RAP
```

### Key Modules (`rua/B601_RS_over_XR-Harness/`)

| Path | Responsibility |
| --- | --- |
| `overlay/rebot_b601_rap/adapter.py` | Implements `MotionBackend`, `StateBackend`, and `EnvBackend` over RAP v3 (`snapshot_read=True`, `plan_only`, `finish_action` keyframe recording, `stop()` queue cancel/latch, safe `return_home()`, aligned payload units, fail-closed write gate). |
| `overlay/rebot_b601_rap/backend.py` | Owns hardware lifecycle (`FakeHardware` or `RealB601Hardware`), `load_station_config()`, unified PNG camera + state snapshot capture, `stop()`, `return_home()`, and thread-safe stepping. |
| `overlay/rebot_b601_rap/server.py` | Standalone gRPC server resolving config from `--config` / `B601_CONFIG` / `XR_B601_CONFIG` (zero hardcoded host paths/ports), running an async `_watchdog()` polling `shutdown_requested` and `max_enabled_duration_s`. |
| `overlay/rebot_b601_rap/hw/` | Bundled pure-NumPy B601-RS kinematics (fail-closed `plan_front_retreat()`), `ThermalGuard` (`115/125/135°C` native RobStride `t_mos` envelope), `TrackingGovernor`, disabled-state fault clearing (incl. residual `flags=0, fault=2`), forward-checked fail-closed `front_home` / `native_homing`, unified `B601_CAN_LOCK_PATH`, `shutdown_requested.wait()` during `hold()`, and fake hardware backend. |
| `overlay/xr_b601_platform_patch.py` | Lazy `MetaPathFinder` hook aligning multi-target RGB + arm reads atomically without mutating `xr-harness` source files. |

---

## 2. Atomic Multi-Camera Snapshot Alignment

Two upstream interactions arise when coupling sequential USB cameras to `rap_visual`:

1. **`frame_id` overwrite**: `Service.snapshot()` replaces `pb.Sample.frame_id` with `<uuid>:<seq>`, breaking PNG-embedded `optical_frame_id` checks.
2. **Cross-tick skew**: concurrent UI/telemetry polling can split `arm.*.state` and `camera.*.rgb` across different store ticks.

When a device advertises `environment.state.semantics.snapshot_read == True`, `xr_b601_platform_patch.py` intercepts RGB reads inside `cerebellum_robot.platform_observations.Reader.Read`, dispatches `snapshot_targets` through one atomic `native_read(..., exact=True)` call, merges non-snapshot targets in original request order, and falls back to `orig_read` on any exception.

---

## 3. Safety Lifecycle

- **Safe-by-default launcher**: `compat/start_b601_rap.sh` defaults to read-only **`--probe`** (no motor torque). Physical motion requires **both** `--allow-motion` and `--operator-authorized`.
- **Preflight checks**: verifies `can0` is `UP` / `ERROR-ACTIVE` / `1000000 bps` and acquires exclusive `fcntl.flock` lock (`B601_CAN_LOCK_PATH`) before opening real hardware.
- **Controlled shutdown & watchdog**: `SIGINT` / `SIGTERM`, `shutdown_requested`, or `max_enabled_duration_s` triggers forward-checked fail-closed safe homing (no outward native fallback; gripper stall inhibits home and raises `HardwareError`) and `mode=0` disable readback before exit.

---

## 4. Verification & Real-Robot Demo

- **Offline suite**: **`17`** hardware-free unit tests (`tests/test_adapter.py` + `tests/test_platform_patch.py`) covering quaternion roundtrips, startup fault whitelisting (incl. residual `flags=0, fault=2`), read-only `--probe` write rejection, gRPC `Describe`/`Read`/`finalize`, `stop()`, safe `return_home()`, `front_home` / gripper stall fail-closed guards, `server.py` watchdog shutdown, and atomic snapshot routing.
- **Real-robot Direct `clean` composite benchmark** (*"Unscrew the light bulb without letting it drop and place it inside the black rectangular box."*): **`3/3 (pilot)`**, mean **`13.5 min`** (`546 s` model / `261 s` tool), **`3.21M` tokens/run** (`96.2%` cache hit). Evaluated using the **same frontier VLM backbone and reasoning configuration** as `uni-robot-agent` (model identifier redacted), with `XR-Harness` additionally calling a local **`SAM3`** visual segmentation service — **`-35%` tokens, `-41%` model time, `-30%` wall time, and `-20%` requests**.

| Unscrew Bulb & Place Into Box — `11:29` run (`41.0 s` timelapse) |
| :---: |
| ![XR-Harness unscrew bulb and place into box](../assets/xr_harness/xr_harness_unscrew_bulb_to_box.gif) |
