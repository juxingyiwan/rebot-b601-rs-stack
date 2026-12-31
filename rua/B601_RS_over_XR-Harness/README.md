[← Back to Repository Root](../../README.md) · [RUA](../README.md) · [QUICKSTART](QUICKSTART.md)

# B601-RS × XR-Harness

> [!NOTE]
> **Status**: Available — sanitized RAP v3 adapter, runtime platform patch, config templates & 17 offline tests populated.  
> Upstream baseline: [`X-Square-Robot/xr-harness`](https://github.com/X-Square-Robot/xr-harness) (`4156958d06ce5a6acf6c74662d5933430df7d534`, MIT, **0** on-disk upstream edits)

Single-process decoupled RAP v3 gRPC Robot-Use Agent (RUA) integration for the encoder-zeroed **Seeed ReBot B601-RS** (6-DoF arm + 1-DoF gripper, 7-D action):

- **Zero external project dependency**: embeds pure-NumPy B601-RS URDF kinematics (fail-closed `plan_front_retreat()`), `ThermalGuard`, `TrackingGovernor`, forward-checked fail-closed `front_home` / `native_homing`, disabled-state startup fault clearing (incl. residual `flags=0, fault=2`), `stop()` / safe `return_home()`, and async server watchdog inside `overlay/rebot_b601_rap/`.
- **Atomic multi-camera snapshot alignment**: `overlay/xr_b601_platform_patch.py` routes `snapshot_read == True` RGB reads through a single `native_read(..., exact=True)` call to preserve optical `frame_id` values and single-capture TCP/camera timestamps without modifying XR-Harness source files.
- **Comparison vs. uni-robot-agent**: evaluated with the same frontier VLM backbone and reasoning configuration (model identifier redacted), plus local SAM3 visual segmentation (*n*=3 each, both **3/3 (pilot)** in Direct `clean` mode). XR-Harness averaged **3.21M** tok/run (96.2% cache hit) and **13.5 min** (546 s model / 261 s tool) — **-35% tokens**, -41% model time, -30% wall time, and -20% requests.

**Docs:** [XR-Harness Deep Dive](../../docs/xr_harness_b601.md)

## Real-Robot Demonstration

Composite task (*"Unscrew the light bulb without letting it drop and place it inside the black rectangular box."*) — 11:29 run (41.0 s timelapse), zero-fault completion:

<table width="100%">
  <tr>
    <td width="100%" align="center">
      <img src="../../assets/xr_harness/xr_harness_unscrew_bulb_to_box.gif" width="84%" alt="XR-Harness unscrew bulb and place into box">
      <br><sub><b>XR-Harness</b> · 11:29 run (41.0 s timelapse) · Direct <code>clean</code></sub>
    </td>
  </tr>
</table>

## Package Layout

```text
rua/B601_RS_over_XR-Harness/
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
    ├── test_adapter.py                    # 12 adapter, gRPC, watchdog & homing unit tests
    └── test_platform_patch.py             # 5 atomic snapshot routing unit tests
```

## Provider Policy

Private relay endpoints, internal model presets, SSH keys, host IPs, ports, and local paths are excluded. Connect any compatible VLM endpoint and local SAM3 server via `XR_BRAIN_API_KEY`, `--base-url`, `--model`, and `--sam3-url`.

> [!WARNING]
> **Safety Redlines**: `compat/start_b601_rap.sh` defaults to read-only `--probe` (no motor torque enable). Physical motion requires both `--allow-motion` and `--operator-authorized` after confirming a clear workspace, verified encoder zero, and reachable e-stop.
