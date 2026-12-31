[← Back to Repository Root](../README.md)

# World Action Models (`wam/`)

**Base Direct Policy** World Action Model (WAM) adaptation entries for the encoder-zeroed **Seeed ReBot B601-RS** (**6-DoF arm + 1-DoF gripper, 7-D action**). Real-robot demonstrations represent qualitative deployment verification (no test-time search/MPC; systematic `k/N` benchmarks pending).

| Package | Primary Repository / Baseline | Scope | Status | Deep Dive |
| --- | --- | --- | :---: | --- |
| [`B601_RS_over_Cosmos-Policy/`](B601_RS_over_Cosmos-Policy/README.md) | [`NVlabs/cosmos-policy`](https://github.com/NVlabs/cosmos-policy) @ `18a2acc` | Base Direct Policy `Cosmos-Predict2-2B`, `16×7` chunks, `5`-step denoising, `8`-step exec (`serial` HTTP pauses), loopback HTTP server/client + fail-closed `front_home` + `Robot Init` (`283` passed, `2` skipped across `49` suites) | Available | [Cosmos Policy Doc](../docs/cosmos_policy_b601.md) |
| [`B601_RS_over_FastWAM/`](B601_RS_over_FastWAM/README.md) | [`juxingyiwan/fastwam`](https://github.com/juxingyiwan/fastwam) | Base Direct Policy `Wan2.2-TI2V-5B` + `ActionDiT`, 7-D base-frame EE-delta, Guided RTC, `432` CPU tests | Standalone Repo | [Summary](../docs/wall_x_and_fastwam.md) |
