# Patch Manifest (`rua/B601_RS_over_uni-robot-agent`)

> **Status**: `Available` — sanitized upstream patch, overlay, compat scripts, configs, and test suites populated.

## 1. Upstream Target

| Target | Baseline Commit | Patch File | Status |
| --- | --- | --- | :---: |
| [`Open-RUA/uni-robot-agent`](https://github.com/Open-RUA/uni-robot-agent) | `96c72ba9dc6f840deac8ff5cba001c91f4100bd2` | [`uni_robot_agent_96c72ba.patch`](uni_robot_agent_96c72ba.patch) | Available |

## 2. Upstream Patch Delta (`+35 / -10` across `6` files)

| File | `+` | `-` | Purpose |
| --- | ---: | ---: | --- |
| `uni_robot_agent/services/actor/registry.py` | `1` | `0` | Lazily register `walloss05` Actor backend |
| `uni_robot_agent/services/environment/client.py` | `4` | `1` | Omit default `capture_observation=True` for backward-compatible wire payloads |
| `uni_robot_agent/services/environment/contracts.py` | `1` | `0` | Add `capture_observation: bool = True` to `StepRequest` |
| `uni_robot_agent/services/environment/primitive.py` | `2` | `2` | Add `publish_step` flag to `PrimitiveExecutor.step` |
| `uni_robot_agent/services/environment/service.py` | `14` | `7` | Gate per-step camera capture behind `deferred_step_observation` capability |
| `uni_robot_agent/tools/hybrid/runner.py` | `13` | `0` | Capture one synchronized snapshot upon chunk completion or early stop |

## 3. Overlay, Configs, Compat & Tests

| Path | Count | Contents |
| --- | --- | --- |
| `overlay/uni_robot_agent/integrations/rebot_b601/` | `17` `.py` | Pure-NumPy FK/DLS-IK/SLERP kinematics, safety lifecycle (`ThermalGuard`, `TrackingGovernor`, `verified_mode0`), `rebot_b601_joint` binding, hardware protocol/fake/driver/cameras, and environment server/hosting |
| `overlay/uni_robot_agent/services/actor/backends/walloss05/` | `5` `.py` | Zero-dependency PyTorch `Wall-OSS-0.5` backend (`config.py`, `model.py`, `processor.py`, `backend.py`, `__init__.py`) |
| `configs/` | `2` files | Sanitized `rebot_b601_direct.example.json` and `rebot_b601_walloss05.example.toml` |
| `compat/` | `2` `.sh` | `check_env.sh` (read-only import/registration check) and `run_offline_tests.sh` (hardware-free pytest runner) |
| `tests/` | `5` `.py` | `test_rebot_b601_{integration,kinematics,safety,hybrid}.py` and `test_walloss05_actor.py` |

## 4. Explicit Exclusions

- `uni_robot_agent/provider/registry.py` (private provider registration)
- Private internal relay provider backend and its tests
- Host-specific paths, CAN USB bus paths, camera by-id serials, motor UIDs, and checkpoint SHA-256 digests (`homing_client_dir` defaults to `null` in the example config; `test_rebot_b601_safety.py` reads `B601_HOMING_CLIENT_DIR` from env).

## 5. Apply / Check / Revert

```bash
source ./config.sh
bash scripts/install_overlay.sh
bash scripts/install_overlay.sh --check
bash scripts/install_overlay.sh --revert
```
