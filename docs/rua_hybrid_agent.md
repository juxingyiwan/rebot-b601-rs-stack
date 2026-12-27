[← Back to Repository Root](../README.md) · [Package README](../agentic_robot/B601_RS_over_RUA/README.md)

# uni-robot-agent × ReBot B601-RS: Hybrid Embodied Agent

Built on [`Open-RUA/uni-robot-agent`](https://github.com/Open-RUA/uni-robot-agent) (`main` @ `96c72ba`), this integration adapts an embodied VLM planner to the physical **Seeed ReBot B601-RS**, supporting both **Direct** analytical control (`direct`, `clean`, `readonly`) and **Hybrid** orchestration (`hybrid`, `clean_hybrid`) combining high-level VLM reasoning with a standalone local **`Wall-OSS-0.5`** Actor service.

---

## 1. Three-Process Local Isolation Architecture

Running entirely on a single workstation with an **RTX 3090 (24 GB)** — zero cluster dependency, zero cross-environment package conflicts:

```mermaid
flowchart LR
    AGENT["Process 3: Agent CLI & Monitor<br/>.venv · :8765<br/>VLM Planner + Hybrid Runner"]
    ENV["Process 1: B601 Environment Server<br/>hardware env · :18830<br/>can0 + 3x V4L2 Cameras (sequential)"]
    ACTOR["Process 2: Standalone Wall-OSS-0.5 Actor<br/>actor env (PyTorch 2.10, bfloat16, sdpa) · :18834<br/>ZERO evo_rlt / lerobot dependency"]

    AGENT <-->|"HTTP / deferred_step_observation"| ENV
    AGENT <-->|"uni_robot_agent.actor.v3 HTTP"| ACTOR
```

### Module Ownership (`agentic_robot/B601_RS_over_RUA/`)

| Path | Responsibility |
| --- | --- |
| `services/actor/backends/walloss05/` | Self-contained Qwen2.5-VL + dual-expert MoE + Flow Matching inference backend (`config.py`, `model.py`, `processor.py`, `backend.py`) with normalized checkpoint SHA-256 verification and chunk-anchor relative/absolute conversion. **Zero `evo_rlt` / `lerobot` imports.** |
| `integrations/rebot_b601/kinematics.py` | Pure-NumPy FK, analytical-Jacobian damped least-squares (DLS) IK, whole-path SLERP interpolation, and `front_home` tucking. |
| `integrations/rebot_b601/safety.py` | `ThermalGuard`, `TrackingGovernor`, `CoordinatedTarget`, `ZeroGripperServo`, signal deferral during homing, and `SIGALRM` deadlines. |
| `integrations/rebot_b601/action_binding.py` | Model-agnostic `rebot_b601_joint` binding (reusable across `walloss05` / `pi05`). |
| `integrations/rebot_b601/environment/` | `adapter.py` (`PathBackend` + `preview_joints()` FK preview), `hosting.py` (main-thread safe shutdown preserving `enabled_session_budget_exhausted` + atomic `environment-outcome.json`), and `server.py` (`--probe` vs `--allow-motion --operator-authorized`). |
| `integrations/rebot_b601/hardware/` | Hardware protocol, fake backend (for hardware-free CI/unit tests), UID identity guard, sequential 3-camera driver, and CAN motor driver. |
| `patches/uni_robot_agent_96c72ba.patch` | Minimal upstream delta (`+35 / -10` lines across `6` files, excluding private provider registry): registers `walloss05` lazily and adds `deferred_step_observation`. |

---

## 2. Key Systems Optimizations

1. **`deferred_step_observation` for Sequential Multi-Camera Rigs**:
   - The station drives 3 USB cameras (`front`, `front_low`, `side`) in `sequential` capture mode to avoid USB controller contention.
   - Without deferral, each `30 Hz` step inside an actor chunk re-opened and captured all 3 cameras, introducing severe chunk stutter.
   - Extending `services/environment/{client,contracts,primitive,service}.py` and `tools/hybrid/runner.py` lets `actor_act` pass `capture_observation=False` for every step inside a `16`-step (max `32`-step) chunk (`~0.53 s @ 30 Hz`), and captures a single synchronized 3-camera snapshot upon chunk completion or early stop.
2. **Fail-Closed Action Conversion**:
   - After scaling `raw * [1, 1, -1, -1, -1, 1, 6]`, out-of-range arm joints (indices `0..5`) are rejected fail-closed; gripper (index `6`) is explicitly clamped to `[0°, 270°]` and mapped to `[0, 1]`.
3. **Hardened Shutdown & Session Lifecycle**:
   - Read-only `--probe` never enables motors; authorized `enable()` executes a whitelisted single-shot latch clear and re-verifies clean telemetry before motion.
   - Homing blocks third-party `disable_torque()`, filters sentinel `6533.6°C` spikes, holds position with zero gap on fault, and disables motors in reverse order with **`verified_mode0`** readback only after all 6 arm joints reach zero.
   - Session budget (`max_enabled_duration_s = 1800.0`, 30 min) triggers graceful homing and preserves `"enabled_session_budget_exhausted"` in atomic `environment-outcome.json`.

---

## 3. Verification Status

| Verification Suite / Real-Robot Run | Result |
| --- | --- |
| `scripts/validation/tool_composition.py` (upstream core) | `8/8 OK` (`0.309 s`) |
| Agent `.venv` full unit tests | `41 passed / 1 skipped` (`5.366 s`) |
| B601 integration, kinematics, safety & hybrid tests | **`32/32 OK`** (`4.982 s`) |
| Standalone `walloss05` Actor backend tests | **`5/5 OK`** (`0.687 s`) |
| CLI `--validate-config` (`clean_hybrid`, `hybrid`, `--vla-review`) | All `Configuration valid` |
| **Direct `clean` real-robot runs** (`"Unscrew the light bulb without letting it drop and place it inside the black rectangular box."`) | Two verified full runs — indoor lighting (`23:26` wall time) and daylight / strong shadows (`18:50` wall time): bulb unscrewed (wrist camera verified empty socket) and placed fully inside the black box, zero fault, `shutdown: completed`, **`verified_mode0`** |
| **20-min session-budget safety test** (prior limit) | Auto-homed cleanly with zero hardware damage; budget raised to `30` min |
| **Hybrid `clean_hybrid` + local `Wall-OSS-0.5` Actor** | Executed initial live `actor_sessions` (`3` sessions, clean `operator_signal` homing & **`verified_mode0`** shutdown in `15.3 s`) |

### Real-Robot Demo Highlights (Direct `clean`)

| Standard Indoor Lighting (`60.2 s` from `23:26` run) | Daylight / Sunlight & Shadows (`57.8 s` from `18:50` run) |
| :---: | :---: |
| ![uni-robot-agent indoor unscrew and place](../assets/rua/rua_unscrew_bulb_to_box_indoor.gif) | ![uni-robot-agent daylight unscrew and place](../assets/rua/rua_unscrew_bulb_to_box_daylight.gif) |

> Internal API relay adapters, private endpoints, and credentials are omitted from `agentic_robot/B601_RS_over_RUA/`; connect any standard OpenAI- or DeepSeek-compatible endpoint via `UNI_ROBOT_AGENT_API_KEY` and `--provider-url`.
