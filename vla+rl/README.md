[← Back to Repository Root](../README.md)

# VLA + RL (`vla+rl/`)

Iterative offline-to-online HIL-RL post-training packages for the encoder-zeroed **Seeed ReBot B601-RS** (**6-DoF arm + 1-DoF gripper, 7-D action**).

| Package | Upstream Baseline | Scope | Status | Deep Dive |
| --- | --- | --- | :---: | --- |
| [`B601_RS_over_Evo-RLT/`](B601_RS_over_Evo-RLT/README.md) | `MINT-SJTU/Evo-RLT` @ `43ae17a` | `Cube2Box` dual-CAN HIL-RL (`3/10 → 7/10`, `0%`-HIL eval), `ScrewBulb` `Wall-OSS-0.5` chunk-anchor relative-action HIL-RL (`8/10 → 10/10` `0%`-HIL eval, `n=10` pilot, `10` HIL eps, `rtc=false`), contact-safe mechanics diagnostics & fail-closed safety guardrails | Available | [Deep Dive](../docs/evo_rlt_deep_dive.md) · [Mechanics](../docs/evo_rlt_screw_bulb_mechanics.md) |
