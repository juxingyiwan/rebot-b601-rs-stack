[← Back to Repository Root](../README.md)

# VLA + RL (`vla+rl/`)

Iterative offline-to-online HIL-RL post-training packages for the encoder-zeroed **Seeed ReBot B601-RS** (6-DoF arm + 1-DoF gripper, 7-D action).

| Package | Upstream Baseline | Scope | Status | Deep Dive |
| --- | --- | --- | :---: | --- |
| [`B601_RS_over_Evo-RLT/`](B601_RS_over_Evo-RLT/README.md) | `MINT-SJTU/Evo-RLT` @ `43ae17a` | Dual-CAN HIL-RL with 0%-HIL autonomous eval (**3/10 → 7/10** Cube2Box; **8/10 → 10/10** ScrewBulb *n*=10 pilot, `rtc=false`) and fail-closed safety guardrails. | Available | [Deep Dive](../docs/evo_rlt_deep_dive.md) · [Mechanics](../docs/evo_rlt_screw_bulb_mechanics.md) |
