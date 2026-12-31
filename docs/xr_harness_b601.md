[← Back to Repository Root](../README.md) · [Package README](../agentic_robot/B601_RS_over_XR-Harness/README.md)

# XR-Harness × ReBot B601-RS: Decoupled RAP v3 Architecture

Built on [`X-Square-Robot/xr-harness`](https://github.com/X-Square-Robot/xr-harness) (`main` @ `4156958d`, `MIT`), this integration exposes the physical **Seeed ReBot B601-RS** through a self-contained single-process **RAP v3 gRPC** adapter (`:50056`) with **`0` on-disk upstream edits**.

---

## 1. Architecture Overview

```mermaid
flowchart LR
    CORE["XR-Harness Core & Brain<br/>VLM Planner + SAM3"]
    PATCH["Runtime Alignment Hook<br/>xr_b601_platform_patch.py<br/>MetaPathFinder · native_read(exact=True)"]
    RAP["Single-Process RAP v3 Server (:50056)<br/>rebot_b601_rap<br/>can0 + 3x V4L2 Cameras (sequential)"]

    CORE <-->|"platform_observations"| PATCH
    PATCH <-->|"RAP v3 gRPC"| RAP
```

### Key Modules (`agentic_robot/B601_RS_over_XR-Harness/`)

| Path | Responsibility |
| --- | --- |
| `overlay/rebot_b601_rap/adapter.py` | Implements `MotionBackend`, `StateBackend`, and `EnvBackend` over RAP v3 (`snapshot_read=True`, `plan_only`, `finish_action` keyframe recording, fail-closed write gate). |
| `overlay/rebot_b601_rap/backend.py` | Owns hardware lifecycle (`FakeHardware` or `RealB601Hardware`), unified PNG camera + state snapshot capture, and thread-safe stepping. |
| `overlay/rebot_b601_rap/server.py` | Standalone gRPC server resolving config from `--config` / `B601_CONFIG` / `XR_B601_CONFIG` (zero hardcoded host paths). |
| `overlay/rebot_b601_rap/hw/` | Bundled pure-NumPy B601-RS kinematics, `ThermalGuard`, `TrackingGovernor`, disabled-state fault clearing, forward-checked safe homing, and fake hardware backend. |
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
- **Preflight checks**: verifies `can0` is `UP` / `ERROR-ACTIVE` / `1000000 bps` and acquires exclusive `fcntl.flock` locks before opening real hardware.
- **Controlled shutdown**: `SIGINT` / `SIGTERM` triggers forward-checked safe homing and `mode=0` disable readback before exit.

---

## 4. Verification & Real-Robot Demo

- **Offline suite**: `13` hardware-free unit tests (`tests/test_adapter.py` + `tests/test_platform_patch.py`) covering quaternion roundtrips, startup fault whitelisting, read-only `--probe` write rejection, gRPC `Describe`/`Read`/`finalize`, `plan_only` and recording contracts, blocked-gripper feedback, full homing sequence, and atomic snapshot routing.
- **Real-robot Direct `clean` composite benchmark** (*"Unscrew the light bulb without letting it drop and place it inside the black rectangular box."*): **`100%` (`3/3`)**, mean **`13.5 min`** (`546 s` model / `261 s` tool), **`3.21M` tokens/run** (`96.2%` cache hit) — **`-35%` tokens, `-41%` model time, `-30%` wall time, and `-20%` requests** vs `uni-robot-agent`.

| Unscrew Bulb & Place Into Box (`41.0 s` highlight from `11:29` run) |
| :---: |
| ![XR-Harness unscrew bulb and place into box](../assets/xr_harness/xr_harness_unscrew_bulb_to_box.gif) |
