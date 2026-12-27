[← Back to Repository Root](../../README.md) · [WAM](../README.md) · [QUICKSTART](QUICKSTART.md)

# B601-RS × Cosmos Policy (`Cosmos-Predict2-2B`)

> **Status**: `Available` (pure B601-RS patch, server overlay, real-robot client, sanitized configs & unit tests populated)  
> Upstream baseline: [`NVlabs/cosmos-policy`](https://github.com/NVlabs/cosmos-policy) (`18a2accadf4e7a3531e56754102af5a24d2316da`)

Pure **Seeed ReBot B601-RS** real-robot adaptation of `Cosmos-Predict2-2B` (policy + world-dynamics joint modeling, zero external experimental modules):

- **Three tabletop tasks**: `drawer` (`100` demos / `49,907` frames), `bowl` (`50` demos / `19,075` frames), `pen` (`50` demos / `16,991` frames).
- **Control contract**: `16×7` joint action chunks, `5`-step denoising, `16` predicted / `8` executed @ `30 Hz` native control, two `224×224` RGB cameras (`front` → primary, `side` → wrist).
- **Server / client split**: FSDP-trained checkpoint exported to a self-contained inference bundle served over loopback/tunneled HTTP (`:8777`), paired with a hardened B601 client (forward-constrained `front_home` + `NativeHome`, active gripper-zero refinement, thermal guard, and deterministic `Robot Init` perturbation evaluation).

Technical report: [`docs/cosmos_policy_b601.md`](../../docs/cosmos_policy_b601.md)

## Real-Robot Demonstrations (Pure B601-RS, `3×`)

| `Grasp the cube to the bowl` | `Grasp the pen to the box` | `Grasp the cube into the closed top drawer` |
| :---: | :---: | :---: |
| ![Cosmos Policy cube to bowl](../../assets/cosmos_policy/cosmos_cube_to_bowl.gif) | ![Cosmos Policy pen to box](../../assets/cosmos_policy/cosmos_pen_to_box.gif) | ![Cosmos Policy cube into drawer](../../assets/cosmos_policy/cosmos_cube_into_drawer.gif) |

<details>
<summary>Cosmos-Predict2-2B world-model future imagination (`t+16`, Robot Init)</summary>

![Cosmos Policy WAM future prediction](../../assets/cosmos_policy/cosmos_wam_future_drawer.gif)

</details>

## Package Layout

```text
wam/B601_RS_over_Cosmos-Policy/
├── README.md                  # Package overview & pure-B601 contract
├── QUICKSTART.md              # Sequential command checklist
├── config.sh                  # Single environment variable entry (${VAR:-default})
├── patches/
│   ├── PATCH_MANIFEST.md      # Per-file diff manifest (3 upstream files, +33/-7)
│   └── cosmos_policy_upstream_18a2acc.patch
├── overlay/
│   └── cosmos_policy/         # 19 pure-B601 modules (config, datasets, train/export/eval/serve/wire)
├── compat/
│   ├── client/                # 33 standalone B601 real-robot client & diagnostic modules
│   ├── run_episode_native.sh  # Unified {cube|pen|drawer} launcher with --print-config
│   ├── check_env.sh           # Read-only server/client contract check
│   └── run_offline_tests.sh   # Hardware-free pytest runner
├── configs/
│   ├── real_v0.example.json   # Sanitized shared real-robot profile
│   └── tasks/*.example.json   # Drawer, bowl & pen task binding templates
├── scripts/
│   └── install_overlay.sh     # Idempotent apply / --check / --revert installer
└── tests/                     # 49 pure-B601 unit test files (278 passed, 2 skipped, 0 failed)
```

## Safety Redlines

- Validate bundles, configs, and homing paths offline before connecting physical hardware.
- Never enable motors or send CAN control frames without explicit on-site operator confirmation and e-stop readiness.
