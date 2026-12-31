[← Back to Repository Root](../README.md)

# Agentic Robot (`agentic_robot/`)

Hybrid embodied VLM planner and skill/policy orchestration packages for **Seeed ReBot B601-RS**.

| Package | Upstream Baseline | Scope | Status | Deep Dive |
| --- | --- | --- | :---: | --- |
| [`B601_RS_over_RUA/`](B601_RS_over_RUA/README.md) | `Open-RUA/uni-robot-agent` @ `96c72ba` | 3-process local isolation, standalone zero-dep `Wall-OSS-0.5` Actor backend, `deferred_step_observation`, pure-NumPy FK/DLS-IK/SLERP | Available | [Deep Dive](../docs/rua_hybrid_agent.md) |
| [`B601_RS_over_XR-Harness/`](B601_RS_over_XR-Harness/README.md) | `X-Square-Robot/xr-harness` @ `4156958d` | Single-process decoupled RAP v3 gRPC adapter (`:50056`), lazy `MetaPathFinder` atomic snapshot alignment, safe `--probe` default, `13` offline tests | Available | [Deep Dive](../docs/xr_harness_b601.md) |
