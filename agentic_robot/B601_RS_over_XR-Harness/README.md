[← Back to Repository Root](../../README.md) · [Agentic Robot](../README.md) · [QUICKSTART](QUICKSTART.md)

# B601-RS × `XR-Harness`

> **Status**: `Available` (sanitized RAP v3 adapter, runtime platform patch, config templates & offline tests populated)  
> Upstream baseline: [`X-Square-Robot/xr-harness`](https://github.com/X-Square-Robot/xr-harness) (`main` @ `4156958d06ce5a6acf6c74662d5933430df7d534`, `MIT`, **`0`** on-disk upstream edits)

Single-process decoupled **RAP v3 gRPC** adapter for running **`XR-Harness`** on the physical **Seeed ReBot B601-RS**:

- **Zero external project dependency**: embeds pure-NumPy B601-RS URDF kinematics, `ThermalGuard`, `TrackingGovernor`, forward-checked safe homing, and disabled-state startup fault clearing inside `overlay/rebot_b601_rap/`.
- **Atomic multi-camera snapshot alignment**: `overlay/xr_b601_platform_patch.py` routes `snapshot_read == True` RGB reads through a single `native_read(..., exact=True)` call to preserve optical `frame_id`s and single-capture TCP/camera timestamps without modifying `xr-harness` source files.
- **Efficiency vs `uni-robot-agent`**: across verified Direct `clean` runs on the same composite bulb-to-box task (`n=3` each, both **`100%`**), `XR-Harness` averaged **`3.21M` tokens/run** (`96.2%` cache hit) and **`13.5 min`** (`546 s` model / `261 s` tool) — **`-35%` tokens, `-41%` model time, `-30%` wall time, and `-20%` requests**.

Technical report: [XR-Harness B601-RS Deep Dive](../../docs/xr_harness_b601.md)

## Real-Robot Demonstration

Composite task (*"Unscrew the light bulb without letting it drop and place it inside the black rectangular box."*) — **`41.0 s` highlight** from an **`11:29`** zero-fault execution:

| Unscrew Bulb & Place Into Box (`41.0 s` highlight from `11:29` run) |
| :---: |
| ![XR-Harness unscrew bulb and place into box](../../assets/xr_harness/xr_harness_unscrew_bulb_to_box.gif) |

## Package Layout

```text
agentic_robot/B601_RS_over_XR-Harness/
├── README.md                              # Package overview & architecture
├── QUICKSTART.md                          # Sequential command checklist
├── config.sh                              # Single env entry (${VAR:-default})
├── patches/PATCH_MANIFEST.md              # Pinned baseline & runtime hook manifest
├── overlay/
│   ├── rebot_b601_rap/                    # 22-file self-contained RAP v3 gRPC adapter
│   └── xr_b601_platform_patch.py          # Lazy MetaPathFinder atomic snapshot patch
├── compat/
│   ├── start_b601_rap.sh                  # Safe-by-default (--probe) RAP v3 launcher
│   ├── configure_xr_harness.sh            # Provider-agnostic site/SAM3 config helper
│   ├── check_env.sh                       # Read-only import & example config check
│   └── run_offline_tests.sh               # Hardware-free unittest/pytest runner
├── configs/
│   ├── station.example.json               # Sanitized B601-RS station template
│   └── calibration/follower1/             # 7-axis calibration template
├── scripts/install_overlay.sh             # Apply / --check / --revert installer
└── tests/
    ├── test_adapter.py                    # 8 adapter, gRPC & homing unit tests
    └── test_platform_patch.py             # 5 atomic snapshot routing unit tests
```

## Provider Policy

Private relay endpoints, internal model presets, SSH keys, and host paths are excluded. Connect any compatible VLM endpoint and SAM3 server via `XR_BRAIN_API_KEY`, `--base-url`, `--model`, and `--sam3-url`.

## Safety Redlines

- `compat/start_b601_rap.sh` defaults to read-only **`--probe`** (no motor torque enable).
- Physical motion requires **both** `--allow-motion` and `--operator-authorized` after confirming a clear workspace, calibrated zero, and reachable e-stop.
