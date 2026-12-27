# Patch Manifest (`vla+rl/B601_RS_over_Evo-RLT`)

## 1. Upstream Target

| Target | Baseline Commit | Patch File | Diff Size |
| --- | --- | --- | :---: |
| [`MINT-SJTU/Evo-RLT`](https://github.com/MINT-SJTU/Evo-RLT) | `43ae17afc9a4eeac9d844a3aeafa5950b6c67a9d` | `patches/evo_rlt_upstream_43ae17a.patch` | `30` files (`+3550 / -859`) |

## 2. Modified Upstream Files (`evo_rlt_upstream_43ae17a.patch`)

| Area | Upstream Files | Summary |
| --- | --- | --- |
| **Packaging** | `pyproject.toml` | Package/entry registration updates |
| **Online Collector & Action Modifier** | `src/evo_rlt/adapters/lerobot/online_collector.py`<br>`src/evo_rlt/adapters/lerobot/policies/action_modifier.py` | Last-frame hold on terminal residual chunks (`1.002 → 0.000`), single-use replay cache reuse, `arm_startup_warmup` deadzone escape |
| **RLT Policy & Processor Core** | `src/evo_rlt/adapters/lerobot/policies/{configuration_rlt,configuration_rlt_ac,configuration_rlt_token}.py`<br>`src/evo_rlt/adapters/lerobot/policies/{dataset_rlt_ac,modeling_rlt,modeling_rlt_ac,modeling_rlt_token}.py`<br>`src/evo_rlt/adapters/lerobot/policies/{processor_rlt_ac,processor_rlt_common,processor_rlt_token}.py`<br>`src/evo_rlt/adapters/lerobot/registry.py` | Relative-action processor hook, `Wall-OSS-0.5` integration, `torch.inference_mode(False)` RTC compatibility, `_rtc_active_worker_generation` isolation, in-memory quantile stats |
| **HIL Recording & Replay Loop** | `src/evo_rlt/adapters/lerobot/record/{backend,cli,common,hil,loop,online_replay,runner}.py` | `defer_encoding=True` (`B=8` batch encode post-homing, `<= 1.65 ms` real-time overhead), `start_with_teleop=true`, `defer_save_until_next_r` rollback, clean state machine |
| **CLI Utilities** | `src/evo_rlt/cli/{build_transition_cache_v2,compute_token_variance,prepare_mix_buckets}.py` | Transition cache & equal-bucket mix tooling updates |
| **Upstream Tests** | `tests/rlt/{test_build_transition_cache_v2,test_offline_dataset,test_online_collector,test_record_entrypoint,test_record_online_replay,test_rlt_ac_rtc}.py` | Updated regression coverage |

## 3. Overlay, Scripts, Configs & Tests

| Directory | Count | Contents |
| --- | :---: | --- |
| `overlay/src/evo_rlt/` | `75` `.py` | `embodiment.py`, `sft_rollout.py`, `relative_action_processor.py`, `vla_backbone.py`, `wall_oss_05/` (`5`), `rebot/` (`56`), `record/{intervals,terminal_keyboard}.py`, `cli/` (`8`) |
| `overlay/scripts/` | `10` files | `_build_backend.py` (`.pth` `libstdc++` loader), `b601_safe_cli.py`, `debug_inspect.py`, `debug_step.sh`, `evaluate_rl_token.py`, `exp_cycle.py`, `plot_rl_token_{evaluation,training}.py`, `rebot.py`, `run_rl_token_experiment.py` |
| `configs/` | `3` `.json` | `rebot_driver_limits.json`, `cube2box_dual_can.example.json`, `screw_bulb_dual_can.example.json` (sanitized) |
| `tests/` | `60` `.py` | `rlt/` (`5`), `rebot/` (`53`), `native_rollout/` (`2`) |

## 4. Apply / Check / Revert

```bash
source ./config.sh
bash scripts/install_overlay.sh
bash scripts/install_overlay.sh --check
bash scripts/install_overlay.sh --revert
```
