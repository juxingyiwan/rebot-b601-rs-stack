[← Back to Repository Root](../../README.md) · [VLA + RL](../README.md) · [QUICKSTART](QUICKSTART.md)

# B601-RS × Evo-RLT

> [!NOTE]
> **Status**: Available — sanitized patch, overlay, scripts, config templates, fail-closed safety guardrails & unit tests populated.  
> Upstream baseline: [`MINT-SJTU/Evo-RLT`](https://github.com/MINT-SJTU/Evo-RLT) (`43ae17afc9a4eeac9d844a3aeafa5950b6c67a9d`)

Real-robot iterative offline-to-online HIL-RL adaptation for the encoder-zeroed **Seeed ReBot B601-RS** (6-DoF arm + 1-DoF gripper, 7-D action). Every round separates dual-CAN HIL corrective data collection (`model_updates_during_recording=False`), offline iterative re-training (pure offline Stage 4 Chunk AC + sparse 0/1 terminal reward), and **0%-HIL** fully autonomous evaluation:

1. **Cube2Box** (historical task alias for *"Grasp the cube to the bowl"*): pi0.5 SFT → RL-Token → Transition Cache → Offline Chunk AC → Dual-CAN HIL collection (`rtc=true`) → clean 50:50 mixed AC → 0%-HIL autonomous eval **3/10 → 7/10** (*n*=10, Exp G2).
2. **ScrewBulb** (*"Unscrew the light bulb"*): Wall-OSS-0.5 chunk-anchor relative arm actions + absolute gripper, unconditional lazy inference tokenization (30 Hz intra-chunk cadence, `rtc=false`, ~11.4 Hz effective closed-loop rate), 10 HIL corrective episodes → 0%-HIL autonomous eval **10/10** (`r01`, *n*=10 pilot; no HIL-DAgger baseline) vs. 8/10 (Wall-OSS-0.5 SFT).

**Docs:** [Evo-RLT Deep Dive](../../docs/evo_rlt_deep_dive.md) · [ScrewBulb Contact Mechanics](../../docs/evo_rlt_screw_bulb_mechanics.md)

## Real-Robot HIL Collection Videos

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <img src="../../assets/evo_rlt/evo_rlt_cube2box_hil.gif" width="100%" alt="Evo-RLT Cube2Box HIL collection">
      <br><sub><b>Cube2Box HIL Collection</b> · Exp G2 <code>r02</code> · 1.5×</sub>
    </td>
    <td width="50%" align="center">
      <img src="../../assets/evo_rlt/evo_rlt_screw_bulb_hil.gif" width="100%" alt="Evo-RLT ScrewBulb HIL collection">
      <br><sub><b>ScrewBulb HIL Collection</b> · <code>r01</code> · 3×</sub>
    </td>
  </tr>
</table>

## Reading Route

| Goal | Document |
| --- | --- |
| Full experimental results, ablations, systems fixes & restored guardrails | [`docs/evo_rlt_deep_dive.md`](../../docs/evo_rlt_deep_dive.md) |
| Contact-safe CAD schematics & uncompensated torque-proxy diagnostics | [`docs/evo_rlt_screw_bulb_mechanics.md`](../../docs/evo_rlt_screw_bulb_mechanics.md) |
| Upstream diff & overlay contract | [`patches/PATCH_MANIFEST.md`](patches/PATCH_MANIFEST.md) |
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
└── tests/                     # 60 hardware-free test modules (rlt/, rebot/, native_rollout/)
```

> [!WARNING]
> **Safety Redlines**: Complete offline validation before connecting physical hardware (`B601_CAN_LOCK_PATH` coordinates exclusive CAN access). Keep `can0` (follower) and `can1` (isomorphic RS leader) unactuated until explicit on-site operator confirmation and e-stop readiness.
