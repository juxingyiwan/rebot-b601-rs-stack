[← Back to Repository Root](../README.md) · [Package README](../rua/B601_RS_over_uni-robot-agent/README.md)

# uni-robot-agent × ReBot B601-RS: RUA & Optional Hybrid Runtime

Built on [`Open-RUA/uni-robot-agent`](https://github.com/Open-RUA/uni-robot-agent) (`main` @ `96c72ba`), this **Robot-Use Agent (RUA)** integration adapts an embodied VLM planner to the encoder-zeroed **Seeed ReBot B601-RS** (**6-DoF arm + 1-DoF gripper, 7-D action**). It supports both **Direct** analytical control (`direct`, `clean`, `readonly` — **`3/3 (pilot)`** benchmarked) and optional **Hybrid** orchestration (`hybrid`, `clean_hybrid` — `15.3 s` live integration smoke test; end-to-end hybrid task evaluation pending) with a standalone local **`Wall-OSS-0.5`** Actor service.

---

## 1. Three-Process Local Isolation Architecture

Running entirely on a single workstation with an **RTX 3090 (24 GB)** — zero cluster dependency, zero cross-environment package conflicts:

```mermaid
flowchart LR
    AGENT["Process 3: Agent CLI & Monitor<br/>agent venv<br/>VLM Planner + Optional Hybrid Runner"]
    ENV["Process 1: B601 Environment Server<br/>hardware env<br/>can0 + 3x V4L2 Cameras (sequential)"]
    ACTOR["Process 2: Standalone Wall-OSS-0.5 Actor<br/>actor env (PyTorch 2.10, bfloat16, sdpa)<br/>ZERO evo_rlt / lerobot dependency"]

    AGENT <-->|"HTTP / deferred_step_observation"| ENV
    AGENT <-->|"uni_robot_agent.actor.v3 HTTP"| ACTOR
```

### Module Ownership (`rua/B601_RS_over_uni-robot-agent/`)

| Path | Responsibility |
| --- | --- |
| `services/actor/backends/walloss05/` | Self-contained Qwen2.5-VL + dual-expert MoE + Flow Matching inference backend (`config.py`, `model.py`, `processor.py`, `backend.py`) with normalized checkpoint SHA-256 verification and chunk-anchor relative/absolute conversion. **Zero `evo_rlt` / `lerobot` imports.** |
| `integrations/rebot_b601/kinematics.py` | Pure-NumPy FK, analytical-Jacobian damped least-squares (DLS) IK, whole-path SLERP interpolation, and fail-closed `plan_front_retreat()` tucking. |
| `integrations/rebot_b601/safety.py` | `ThermalGuard` (`115/125/135°C` native RobStride `t_mos` envelope), `TrackingGovernor`, `CoordinatedTarget`, `ZeroGripperServo`, signal deferral during homing, and `SIGALRM` deadlines. |
| `integrations/rebot_b601/action_binding.py` | Model-agnostic `rebot_b601_joint` binding (reusable across `walloss05` / `pi05`). |
| `integrations/rebot_b601/environment/` | `adapter.py` (`PathBackend` + `preview_joints()` FK preview), `hosting.py` (main-thread safe shutdown preserving `enabled_session_budget_exhausted` + atomic `environment-outcome.json`), and `server.py` (`--probe` vs `--allow-motion --operator-authorized`). |
| `integrations/rebot_b601/hardware/` | Hardware protocol, fake backend (for hardware-free CI/unit tests), UID identity guard, sequential 3-camera driver, and CAN motor driver with unified `B601_CAN_LOCK_PATH` locking and `shutdown_requested.wait()` during `hold()`. |
| `patches/uni_robot_agent_96c72ba.patch` | Minimal upstream delta (`+35 / -10` lines across `6` files, excluding private provider registry): registers `walloss05` lazily and adds `deferred_step_observation`. |

---

## 2. Key Systems Optimizations

1. **`deferred_step_observation` for Sequential Multi-Camera Rigs**:
   - The station drives 3 USB cameras (`front`, `front_low`, `side` [wrist]) in `sequential` capture mode to avoid USB controller contention.
   - Without deferral, each `30 Hz` step inside an actor chunk re-opened and captured all 3 cameras, introducing severe chunk stutter.
   - Extending `services/environment/{client,contracts,primitive,service}.py` and `tools/hybrid/runner.py` lets `actor_act` pass `capture_observation=False` for every step inside a `16`-step (max `32`-step) chunk (`~0.53 s @ 30 Hz`), and captures a single synchronized 3-camera snapshot upon chunk completion or early stop.
2. **Fail-Closed Action Conversion**:
   - After scaling `q_phys = q_lerobot_cmd * [1, 1, -1, -1, -1, 1, 6]`, out-of-range arm joints (indices `0..5`) are rejected fail-closed; gripper (index `6`) is explicitly clamped to `[0°, 270°]` and mapped to `[0, 1]`.
3. **Hardened Shutdown & Session Lifecycle**:
   - Read-only `--probe` never enables motors; authorized `enable()` executes a whitelisted single-shot latch clear and re-verifies clean telemetry before motion.
   - Homing blocks third-party `disable_torque()`, filters RobStride sentinel `6533.6°C` spikes, raises `SafetyError` on gripper-zero stall (`10.0 s` refinement cap), holds position with zero gap on fault, and disables motors in reverse order with **`verified_mode0`** readback only after all 6 arm joints reach zero.
   - Session budget (`max_enabled_duration_s = 1800.0`, 30 min) triggers graceful homing and preserves `"enabled_session_budget_exhausted"` in atomic `environment-outcome.json`.

---

## 3. Verification Status & Batch Reconciliation

Both `uni-robot-agent` and `XR-Harness` were evaluated with the **same frontier VLM backbone and reasoning configuration** (model identifier redacted); `XR-Harness` additionally calls a local **`SAM3`** visual segmentation service.

| Verification Suite / Real-Robot Batch | Result |
| --- | --- |
| `scripts/validation/tool_composition.py` (upstream core) | `8/8 OK` (`0.309 s`) |
| Agent `.venv` full unit tests | `41 passed / 1 skipped` (`5.366 s`) |
| B601 integration, kinematics, safety & hybrid tests | **`32/32 OK`** (full lab suite incl. `Cosmos` homing integration via `B601_HOMING_CLIENT_DIR`, `0` skipped) |
| Standalone `walloss05` Actor backend tests | **`5/5 OK`** (`0.687 s`) |
| CLI `--validate-config` (`clean`, `clean_hybrid`, `hybrid`, `--vla-review`) | All `Configuration valid` |
| **Dec 31 paired benchmark batch — Direct `clean` (`n=3`)** (*"Unscrew the light bulb without letting it drop and place it inside the black rectangular box."*) | **`3/3 (pilot)`** — run durations: **`16.00 min`** (`959.7 s`, `9` turns, `288` steps), **`20.85 min`** (`1251.0 s`, `9` turns, `301` steps — timelapse below, `19:26` active clip), **`20.70 min`** (`1241.8 s`, `10` turns, `315` steps) → mean **`19.2 min`** (`1150.8 s`: `929 s` model / `207 s` tool / `~15 s` harness overhead), **`4.93M` tok/run** (`97.7%` cache hit), **`verified_mode0`** |
| **Dec 24 earlier verification runs — Direct `clean`** | `18:50` daylight (`1183.5 s`) and `23:26` indoor (`1451.6 s`) full runs (separate earlier batch, not pooled into the Dec 31 `19.2 min` benchmark mean) |
| **20-min session-budget timeout safety test** (prior limit) | `1233.3 s` auto-homed cleanly with zero hardware damage; budget raised to `30` min |
| **Hybrid `clean_hybrid` + local `Wall-OSS-0.5` Actor** | `15.3 s` live integration smoke test (`3` `actor_sessions`, clean `operator_signal` homing & **`verified_mode0`**); end-to-end hybrid task evaluation pending |

### Real-Robot Demo Highlight (Direct `clean`)

| Unscrew Bulb & Place Into Box — `19:26` run (`59.1 s` timelapse) |
| :---: |
| ![uni-robot-agent unscrew bulb and place into box](../assets/rua/rua_unscrew_bulb_to_box.gif) |

> Internal API relay adapters, private endpoints, and credentials are omitted from `rua/B601_RS_over_uni-robot-agent/`; connect any standard OpenAI- or DeepSeek-compatible endpoint via `UNI_ROBOT_AGENT_API_KEY` and `--provider-url`.
