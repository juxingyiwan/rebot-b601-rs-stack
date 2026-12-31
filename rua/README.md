[← Back to Repository Root](../README.md)

# RUA (`rua/`)

Robot-Use Agent (RUA) integrations for the encoder-zeroed **Seeed ReBot B601-RS** (6-DoF arm + 1-DoF gripper, 7-D action), evaluated with the same frontier VLM backbone and reasoning configuration (XR-Harness adds local SAM3).

| Package | Upstream Baseline | Scope | Status | Deep Dive |
| --- | --- | --- | :---: | --- |
| [`uni-robot-agent`](B601_RS_over_uni-robot-agent/README.md) | `Open-RUA/uni-robot-agent` @ `96c72ba` | 3-process local isolation with Direct `clean` **10/10** (*n*=10) and optional Wall-OSS-0.5 Actor (`clean_hybrid` 15.3 s smoke test). | Available | [Deep Dive](../docs/rua_hybrid_agent.md) |
| [`XR-Harness`](B601_RS_over_XR-Harness/README.md) | `X-Square-Robot/xr-harness` @ `4156958d` | Single-process decoupled RAP v3 gRPC adapter with local SAM3, Direct `clean` **10/10** (*n*=10), and 18 offline tests. | Available | [Deep Dive](../docs/xr_harness_b601.md) |
