[← Back to Repository Root](../README.md)

# World Action Models (`wam/`)

World Action Model (WAM) adaptation entries for **Seeed ReBot B601-RS**.

| Package | Primary Repository / Baseline | Scope | Status | Deep Dive |
| --- | --- | --- | :---: | --- |
| [`B601_RS_over_Cosmos-Policy/`](B601_RS_over_Cosmos-Policy/README.md) | [`NVlabs/cosmos-policy`](https://github.com/NVlabs/cosmos-policy) @ `18a2acc` | Pure B601-RS `Cosmos-Predict2-2B`, `16×7` chunks, `5`-step denoising, `8`-step exec @ `30 Hz`, HTTP server/client + `front_home` + `Robot Init` (`278` offline tests passed) | Available | [Cosmos Policy Doc](../docs/cosmos_policy_b601.md) |
| [`B601_RS_over_FastWAM/`](B601_RS_over_FastWAM/README.md) | [`juxingyiwan/fastwam`](https://github.com/juxingyiwan/fastwam) | `Wan2.2-TI2V-5B` + `ActionDiT`, 7-D base-frame EE-delta, Guided RTC, `432` CPU tests | Standalone Repo | [Summary](../docs/wall_x_and_fastwam.md) |
