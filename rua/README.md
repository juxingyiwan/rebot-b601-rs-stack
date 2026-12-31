[← Back to Repository Root](../README.md)

# RUA (`rua/`)

**Robot-Use Agent (RUA)** integrations for the encoder-zeroed **Seeed ReBot B601-RS** (**6-DoF arm + 1-DoF gripper, 7-D action**), evaluated with the same frontier VLM backbone and reasoning configuration (model identifier redacted).

| Package | Upstream Baseline | Scope | Status | Deep Dive |
| --- | --- | --- | :---: | --- |
| [`uni-robot-agent`](B601_RS_over_uni-robot-agent/README.md) | `Open-RUA/uni-robot-agent` @ `96c72ba` | 3-process local isolation, Direct `clean` `3/3 (pilot)` + optional `Wall-OSS-0.5` Actor backend (`clean_hybrid` `15.3 s` smoke test), `deferred_step_observation`, pure-NumPy FK/DLS-IK/SLERP | Available | [Deep Dive](../docs/rua_hybrid_agent.md) |
| [`XR-Harness`](B601_RS_over_XR-Harness/README.md) | `X-Square-Robot/xr-harness` @ `4156958d` | Single-process decoupled RAP v3 gRPC adapter + local `SAM3`, Direct `clean` `3/3 (pilot)`, lazy `MetaPathFinder` atomic snapshot alignment, safe `--probe` default, `17` offline tests | Available | [Deep Dive](../docs/xr_harness_b601.md) |
