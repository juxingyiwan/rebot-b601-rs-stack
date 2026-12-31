# Attribution & Notice

This repository consolidates original ReBot B601-RS real-robot engineering, algorithms, adapters, tests, calibration tools, and experimental documentation built on top of several open-source upstream projects. All upstream components retain their original copyrights and licenses.

## License Scope (3-Tier Boundary)

- **Original code, tools, scripts, configs & documentation** (`overlay/`, `compat/`, `tools/`, `scripts/`, `configs/`, `docs/`): licensed under **Apache-2.0** ([LICENSE](LICENSE)).
- **Upstream patches** (`patches/*.patch`): distributed under terms compatible with each respective upstream baseline (`Apache-2.0` for `Evo-RLT` and `Cosmos-Policy`; `MIT` for `Open-RUA/uni-robot-agent` and `X-Square-Robot/xr-harness`).
- **Third-party pretrained weights & datasets** (`Wall-OSS-0.5`, `Cosmos-Predict2-2B`, `Wan2.2-TI2V-5B`, `pi0.5`, etc.): **not redistributed** in this repository; obtain them directly under their respective original licenses.

## Upstream Projects & Baselines

| Component / Track | Upstream Project | Baseline Commit / Ref | Upstream License | Scope of Original Work in This Repo |
| --- | --- | --- | --- | --- |
| `vla+rl/B601_RS_over_Evo-RLT/` | [`MINT-SJTU/Evo-RLT`](https://github.com/MINT-SJTU/Evo-RLT) | `43ae17a` | `Apache-2.0` *(declared in upstream `pyproject.toml` & `README.md`)* | ReBot B601-RS dual-CAN adapter, `Wall-OSS-0.5` integration, chunk-anchor relative-action processor, `defer_encoding` online replay optimization, `arm_startup_warmup` with RTC generation isolation, `exp_cycle` workflow CLI, `Cube2Box` HIL-RL experiments, `ScrewBulb` contact-safe mechanics analysis, and fail-closed safety guardrails/tests. |
| `rua/B601_RS_over_uni-robot-agent/` | [`Open-RUA/uni-robot-agent`](https://github.com/Open-RUA/uni-robot-agent) | `96c72ba` | `MIT` | ReBot B601-RS integration (`integrations/rebot_b601/`), standalone zero-dependency PyTorch `Wall-OSS-0.5` Actor backend (`services/actor/backends/walloss05/`), minimal `deferred_step_observation` patch, and unit tests. |
| `rua/B601_RS_over_XR-Harness/` | [`X-Square-Robot/xr-harness`](https://github.com/X-Square-Robot/xr-harness) | `4156958d` | `MIT` | Self-contained single-process RAP v3 gRPC adapter (`rebot_b601_rap/`), lazy `MetaPathFinder` atomic snapshot patch (`xr_b601_platform_patch.py`), sanitized config templates, safe-by-default `--probe` launcher, and `18` offline unit tests (`0` on-disk upstream edits). |
| `wam/B601_RS_over_Cosmos-Policy/` | [`NVlabs/cosmos-policy`](https://github.com/NVlabs/cosmos-policy) | `18a2acc` | `Apache-2.0` | Base Direct Policy ReBot B601-RS `Cosmos-Predict2-2B` data prep, FSDP fine-tuning, bundle export, loopback HTTP serving, forward-constrained homing, active gripper-zero refinement, and deterministic `Robot Init` client. *(Non-B601 experimental modules excluded.)* |
| `vla/B601_RS_over_Wall-OSS-0.5/` & `docs/wall_x_and_fastwam.md` (Wall-X) | [`X-Square-Robot/wall-x`](https://github.com/X-Square-Robot/wall-x) / [`juxingyiwan/wall-x`](https://github.com/juxingyiwan/wall-x) | `ce2a1ae` / `7150472` | `Apache-2.0` | Flow RTC deployment adapter, B601-RS `6-DoF arm + 1-DoF gripper (7-D action)` adaptation, long-horizon `Unscrew the light bulb` (standard & lighting perturbation), and LIBERO / RoboTwin 2.0 (5-task subset) evaluations (hosted in `juxingyiwan/wall-x`). |
| `wam/B601_RS_over_FastWAM/` & `docs/wall_x_and_fastwam.md` (FastWAM) | [`yuantianyuan01/FastWAM`](https://github.com/yuantianyuan01/FastWAM) / [`juxingyiwan/fastwam`](https://github.com/juxingyiwan/fastwam) | `7faa711` / `e22c19b` | `MIT` *(retaining third-party headers)* | 7-D base-frame EE-delta adaptation, Guided RTC integration, provenance auditing, and CPU regression suite (hosted in `juxingyiwan/fastwam`). |
| Hardware / URDF Reference | [`Seeed-Projects/reBot-DevArm`](https://github.com/Seeed-Projects/reBot-DevArm) | — | `CERN-OHL-W-2.0` | Hardware/URDF specifications referenced as external interface only; no hardware design source files redistributed. |
| LeRobot Dataset & Runtime Base | [`huggingface/lerobot`](https://github.com/huggingface/lerobot) | — | `Apache-2.0` | LeRobot v3.0 dataset and runtime interfaces. |
| `tools/apriltag_camera_align/` | Standalone original tool | — | `Apache-2.0` | Dual-AprilTag fixed-pixel 2D view alignment web application, runtime resolution switching, 2D/3D threshold decoupling, atomic backup history, and `130` pytest tests. |

## Excluded Materials

This repository intentionally excludes:
- Private repositories and internal research branches.
- Model weights, datasets, binary wheels, raw telemetry dumps, and full-resolution MP4 videos (HD videos are linked externally via GitHub Pages).
- Host-specific paths, ports, private/public network addresses, hardware UIDs/serials, custom API relay backends, and credentials.
