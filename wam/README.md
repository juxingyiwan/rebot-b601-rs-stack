[← Back to Repository Root](../README.md)

# World Action Models (`wam/`)

Base Direct Policy World Action Model (WAM) adaptation entries for the encoder-zeroed **Seeed ReBot B601-RS** (6-DoF arm + 1-DoF gripper, 7-D action). Real-robot demonstrations represent qualitative deployment verification (no test-time search/MPC; systematic *k*/*N* benchmarks pending).

| Package | Primary Repository / Baseline | Scope | Status | Deep Dive |
| --- | --- | --- | :---: | --- |
| [`B601_RS_over_Cosmos-Policy/`](B601_RS_over_Cosmos-Policy/README.md) | [`NVlabs/cosmos-policy`](https://github.com/NVlabs/cosmos-policy) @ `18a2acc` | Cosmos-Predict2-2B Base Direct Policy over loopback HTTP with `front_home`, Robot Init, and 283 passing tests (39 pytest suites). | Available | [Cosmos Policy Doc](../docs/cosmos_policy_b601.md) |
| [`B601_RS_over_FastWAM/`](B601_RS_over_FastWAM/README.md) | [`juxingyiwan/fastwam`](https://github.com/juxingyiwan/fastwam) | Wan2.2-TI2V-5B + ActionDiT predicting 7-D base-frame EE-delta with Guided RTC and **432** CPU regression tests. | Standalone Repo | [Summary](../docs/wall_x_and_fastwam.md) |
