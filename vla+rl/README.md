[← Back to Repository Root](../README.md)

# VLA + RL (`vla+rl/`)

Real-robot offline-to-online reinforcement learning post-training packages for **Seeed ReBot B601-RS**.

| Package | Upstream Baseline | Scope | Status | Deep Dive |
| --- | --- | --- | :---: | --- |
| [`B601_RS_over_Evo-RLT/`](B601_RS_over_Evo-RLT/README.md) | `MINT-SJTU/Evo-RLT` @ `43ae17a` | `Cube2Box` dual-CAN HIL (`3/10 → 7/10`), `ScrewBulb` (`Wall-OSS-0.5` SFT `8/10` → HIL `r01` `10/10` with `10` HIL eps) `Wall-OSS-0.5` chunk-anchor relative-action RLT & contact-safe mechanics | Available | [Deep Dive](../docs/evo_rlt_deep_dive.md) · [Mechanics](../docs/evo_rlt_screw_bulb_mechanics.md) |
