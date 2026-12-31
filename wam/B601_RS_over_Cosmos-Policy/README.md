[← Back to Repository Root](../../README.md) · [WAM](../README.md) · [QUICKSTART](QUICKSTART.md)

# B601-RS × Cosmos Policy (`Cosmos-Predict2-2B`)

> **Status**: `Available` (**Base Direct Policy** patch, server overlay, hardened real-robot client, sanitized configs & `49` offline test suites populated)  
> Upstream baseline: [`NVlabs/cosmos-policy`](https://github.com/NVlabs/cosmos-policy) (`18a2accadf4e7a3531e56754102af5a24d2316da`)

**Base Direct Policy** real-robot adaptation of `Cosmos-Predict2-2B` on the encoder-zeroed **Seeed ReBot B601-RS** (**6-DoF arm + 1-DoF gripper, 7-D action**; non-B601 experimental modules excluded). Real-robot demonstrations represent **qualitative deployment verification** using direct policy inference without test-time search or MPC (`k/N` benchmark pending):

- **Three tabletop tasks**: `drawer` (`100` demos / `49,907` frames), `bowl` (`50` demos / `19,075` frames), `pen` (`50` demos / `16,991` frames).
- **Control contract**: `16×7` joint action chunks, `5`-step denoising, `16` predicted / `8` executed (`serial` HTTP pauses between chunks, `30 Hz` intra-chunk target), two `224×224` RGB cameras (`b601_common.py` defaults `top`/`wrist`; `prepare_b601_data.py` supports `--primary-camera`/`--wrist-camera` overrides for `front`/`side`).
- **Server / client split**: FSDP-trained checkpoint exported to a self-contained inference bundle served over loopback HTTP (`serve.py`, validated via `ipaddress`), paired with a hardened B601 client (`--preflight` default, `--execute --operator-authorized` required for motion, unified `B601_CAN_LOCK_PATH` / `B601_CAN_CHANNEL`, fail-closed `65°C` thermal cutoff rejecting non-finite and wraparound readings, fail-closed `front_home` / gripper-zero stall handling, and deterministic `Robot Init` perturbation).

Technical report: [`docs/cosmos_policy_b601.md`](../../docs/cosmos_policy_b601.md)

## Real-Robot Demonstrations (Base Direct Policy, `3×`)

| `Grasp the cube to the bowl` | `Grasp the pen to the box` | `Grasp the cube into the closed top drawer` |
| :---: | :---: | :---: |
| ![Cosmos Policy cube to bowl](../../assets/cosmos_policy/cosmos_cube_to_bowl.gif) | ![Cosmos Policy pen to box](../../assets/cosmos_policy/cosmos_pen_to_box.gif) | ![Cosmos Policy cube into drawer](../../assets/cosmos_policy/cosmos_cube_into_drawer.gif) |

<details>
<summary>Diagnostic future imagination (`t+16`, does not alter executed actions)</summary>

![Cosmos Policy WAM future prediction](../../assets/cosmos_policy/cosmos_wam_future_drawer.gif)

</details>

## Package Layout

```text
wam/B601_RS_over_Cosmos-Policy/
├── README.md                  # Package overview & Base Direct Policy contract
├── QUICKSTART.md              # Sequential command checklist
├── config.sh                  # Single environment variable entry (${VAR:-default})
├── patches/
│   ├── PATCH_MANIFEST.md      # Per-file diff manifest (3 upstream files, +33/-7)
│   └── cosmos_policy_upstream_18a2acc.patch
├── overlay/
│   └── cosmos_policy/         # 19 pure-B601 modules (config, datasets, train/export/eval/serve/wire)
├── compat/
│   ├── client/                # 33 standalone B601 real-robot client & diagnostic modules
│   ├── run_episode_native.sh  # Unified {cube|pen|drawer} launcher (default --preflight)
│   ├── check_env.sh           # Read-only server/client contract check
│   └── run_offline_tests.sh   # Hardware-free pytest runner
├── configs/
│   ├── real_v0.example.json   # Sanitized shared real-robot profile
│   └── tasks/*.example.json   # Drawer, bowl & pen task binding templates
├── scripts/
│   └── install_overlay.sh     # Idempotent apply / --check / --revert installer
└── tests/                     # 49 pure-B601 unit test files (283 passed, 2 skipped in lab env)
```

## Safety Redlines

- Validate bundles, configs, and homing paths offline before connecting physical hardware.
- `compat/run_episode_native.sh` defaults to read-only **`--preflight`**; physical motion requires **both** `--execute` and `--operator-authorized` with e-stop readiness.
