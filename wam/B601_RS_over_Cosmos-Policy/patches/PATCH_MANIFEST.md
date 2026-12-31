# Patch Manifest (`wam/B601_RS_over_Cosmos-Policy`)

> **Status**: `Available` — pure ReBot B601-RS upstream patch, server overlay, real-robot client, sanitized configs, and unit tests populated.

## 1. Upstream Target

| Target | Baseline Commit | Patch File | Status |
| --- | --- | --- | :---: |
| [`NVlabs/cosmos-policy`](https://github.com/NVlabs/cosmos-policy) | `18a2accadf4e7a3531e56754102af5a24d2316da` | [`cosmos_policy_upstream_18a2acc.patch`](cosmos_policy_upstream_18a2acc.patch) | Available |

## 2. Upstream Patch Delta (`+33 / -7` across `3` files)

| File | `+` | `-` | Purpose |
| --- | ---: | ---: | --- |
| `cosmos_policy/constants.py` | `12` | `2` | Add `B601_CONSTANTS` (`16×7`) and `"b601"` platform dispatch |
| `cosmos_policy/config/experiment/cosmos_policy_experiment_configs.py` | `3` | `0` | Call `register_b601_configs()` at end of `register_configs()` |
| `cosmos_policy/experiments/robot/cosmos_utils.py` | `18` | `5` | Dispatch `suite == "b601"` RGB preprocessing, camera ordering, `min/max` proprio normalization, dynamic `action_dim`, and future-state latent replacement |

Verified cleanly with `git apply --check`, `git apply`, and `git apply --reverse --check` against unmodified `18a2accadf4e7a3531e56754102af5a24d2316da` blobs.

## 3. Overlay, Client, Configs, Compat & Tests

| Path | Count | Contents |
| --- | --- | --- |
| `overlay/cosmos_policy/config/` | `3` `.py` | `b601_callbacks.py`, `b601_epoch_trainer.py`, `experiment/b601.py` |
| `overlay/cosmos_policy/datasets/` | `5` `.py` | `b601_common.py`, `b601_dataset.py`, `b601_epoch_loader.py`, `prepare_b601_data.py`, `save_b601_t5_text_embeddings.py` |
| `overlay/cosmos_policy/experiments/robot/b601/` | `11` `.py` | `__init__.py`, `batch_size.py`, `check_model_contract.py`, `eval_offline.py`, `export_checkpoint.py`, `policy.py`, `preflight.py`, `serve.py`, `train.py`, `wam_prediction.py`, `wire.py` (pure base-policy HTTP server & wire contract) |
| `compat/client/` | `33` `.py` | Standalone B601 hardware client (`25` top-level modules: `episode.py`, `client.py`, `front_home.py`, `native_homing.py`, `home_geometry.py`, `robot_init.py`, `zero_servo.py`, `recording_camera.py`, etc. + `8` `tools/` & diagnostics modules) |
| `compat/*.sh` | `3` `.sh` | `run_episode_native.sh` (with validated `--print-config`), `check_env.sh`, `run_offline_tests.sh` |
| `configs/` | `4` `.json` | Sanitized `real_v0.example.json` and `tasks/{closed_top_drawer,grasp_cube_to_bowl,pick_pen}.example.json` |
| `tests/` | `50` `.py` | Hardware-free pure-B601 tests (`__init__.py`, `conftest.py`, `39` pytest unit-test suites, `1` compat re-export `test_transport_retry.py`, and `8` standalone loop scripts; `bash compat/run_offline_tests.sh` in lab env: **283 passed, 2 skipped, 0 failed**; `27` driver-free pure-Python suites run on every push in GitHub Actions CI) |

### Offline Verification Baseline

`bash compat/run_offline_tests.sh` exits `0` on Linux in the lab env with **283 passed, 2 skipped, 0 failed** (zero physical hardware touched). `test_robot_init_recording_loop.py` is guarded under `if __name__ == "__main__":` so it runs cleanly as a standalone script while remaining import-safe under `pytest`.

## 4. Explicit Exclusions

- All non-B601 research branches, simulation benchmark adapters, and experimental test-time adaptation modules (removed from both `overlay/`, `compat/client/`, and `tests/`).
- Internal network/tunnel helper scripts, cluster node names, private IPs, usernames, hardcoded camera serials, model weights, datasets, and rollout archives.

## 5. Apply / Check / Revert

```bash
source ./config.sh
bash scripts/install_overlay.sh
bash scripts/install_overlay.sh --check
bash scripts/install_overlay.sh --revert
```
