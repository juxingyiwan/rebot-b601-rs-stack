[← Back to Repository Root](../../README.md) · [VLA + RL](../README.md) · [QUICKSTART](QUICKSTART.md)

# B601-RS × Evo-RLT

> **Status**: `Available` (sanitized patch, overlay, scripts, config templates & unit tests populated)  
> Upstream baseline: [`MINT-SJTU/Evo-RLT`](https://github.com/MINT-SJTU/Evo-RLT) (`main` @ `43ae17afc9a4eeac9d844a3aeafa5950b6c67a9d`)

Real-robot offline-to-online reinforcement learning adaptation for **Seeed ReBot B601-RS**, covering:

1. **`Cube2Box`** (`pi0.5` SFT → RL-Token → Transition Cache → Offline Chunk AC → Dual-CAN HIL Online Replay → clean 50:50 mixed AC, **`3/10 → 7/10`** in Exp Group 2).
2. **`ScrewBulb`** (`Wall-OSS-0.5` chunk-anchor relative arm actions + absolute gripper, lazy inference tokenization, `Wall-OSS-0.5` SFT **`8/10`** → Evo-RLT HIL `r01` **`10/10`** with `10` online HIL episodes, contact-safe manipulation analysis).

Technical reports: [Evo-RLT Deep Dive](../../docs/evo_rlt_deep_dive.md) · [ScrewBulb Contact Mechanics](../../docs/evo_rlt_screw_bulb_mechanics.md)

## Real-Robot HIL Demonstrations

| `Cube2Box` HIL (Exp G2 `r02`, `1.5×`) | `ScrewBulb` HIL (`r01`, `3×`) |
| :---: | :---: |
| ![Evo-RLT Cube2Box HIL](../../assets/evo_rlt/evo_rlt_cube2box_hil.gif) | ![Evo-RLT ScrewBulb HIL](../../assets/evo_rlt/evo_rlt_screw_bulb_hil.gif) |

## Reading Route

| Goal | Document |
| --- | --- |
| Full experimental results, ablations & systems fixes | [`docs/evo_rlt_deep_dive.md`](../../docs/evo_rlt_deep_dive.md) |
| Contact-safe CAD schematics & wrench telemetry | [`docs/evo_rlt_screw_bulb_mechanics.md`](../../docs/evo_rlt_screw_bulb_mechanics.md) |
| Planned upstream diff & overlay contract | [`patches/PATCH_MANIFEST.md`](patches/PATCH_MANIFEST.md) |
| Sequential command checklist | [`QUICKSTART.md`](QUICKSTART.md) |

## Package Layout

```text
vla+rl/B601_RS_over_Evo-RLT/
├── README.md                  # Package overview & architecture
├── QUICKSTART.md              # Sequential command checklist
├── config.sh                  # Single environment variable entry (${VAR:-default})
├── patches/
│   ├── PATCH_MANIFEST.md      # Per-file diff manifest (30 upstream files)
│   └── evo_rlt_upstream_43ae17a.patch
├── overlay/
│   ├── src/evo_rlt/           # 75 Python modules: B601 dual-CAN, Wall-OSS-0.5, relative-action, CLI
│   └── scripts/               # 10 scripts: _build_backend.py, b601_safe_cli.py, RL-token eval & plots
├── compat/
│   ├── check_env.sh           # Read-only env & policy registration check
│   └── run_offline_tests.sh   # Hardware-free pytest runner
├── configs/                   # Sanitized driver limits & Cube2Box/ScrewBulb example plans
├── scripts/
│   └── install_overlay.sh     # Idempotent apply / --check / --revert installer
└── tests/                     # 60 hardware-free tests (rlt/, rebot/, native_rollout/)
```

## Safety Redlines

- Complete offline validation before connecting physical hardware.
- Keep `can0` (follower) and `can1` (leader) unactuated until explicit on-site operator confirmation and e-stop readiness.
