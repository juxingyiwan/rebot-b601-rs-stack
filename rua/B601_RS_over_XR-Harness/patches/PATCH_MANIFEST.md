# Patch & Runtime Alignment Manifest (`B601_RS_over_XR-Harness`)

- **Upstream Repository**: [`X-Square-Robot/xr-harness`](https://github.com/X-Square-Robot/xr-harness)
- **Pinned Commit**: `4156958d06ce5a6acf6c74662d5933430df7d534`
- **Upstream License**: `MIT`
- **On-disk Upstream Source Edits**: **`0` files** (zero `.patch` mutations against `xr-harness`)

## Runtime Overlay & Alignment Modules

All ReBot B601-RS integration lives under `overlay/` and is installed cleanly into `$XR_HARNESS_REPO/adapters/` via `scripts/install_overlay.sh` (with `--check` and `--revert`):

| File / Directory | Purpose |
| --- | --- |
| `overlay/rebot_b601_rap/` | Self-contained single-process RAP v3 gRPC adapter (`adapter.py`, `backend.py`, `server.py`, `profiles.py`, `constants.py`, and `hw/` kinematics, safety, homing, identity, camera, driver, and fake backends). |
| `overlay/xr_b601_platform_patch.py` | Lazy `MetaPathFinder` runtime alignment hook loaded via `xr_b601_obs_fix.pth` in the resident platform venv (`XR_PLATFORM_PY`). |

## Why `xr_b601_platform_patch.py` Exists (2 Upstream Interactions)

For devices advertising `environment.state.semantics.snapshot_read == True`, multi-target reads containing `rgb` through `cerebellum_robot.platform_observations.Reader.Read` route the device's `snapshot_targets` through a single atomic `native_read(..., exact=True)` call:

1. **Preserve optical `frame_id`**: prevents `Service.snapshot()` from overwriting `pb.Sample.frame_id` with `<uuid>:<seq>`, keeping PNG-embedded extrinsics (`optical_frame_id`) consistent.
2. **Single-capture TCP/camera alignment**: prevents `arm.*.state` and `camera.*.rgb` from spanning different store ticks under concurrent telemetry polling, preserving shared `capture_id` and `timestamp_unix_ns`.

Any device without `snapshot_read == True`, non-RGB reads, operation reads, or `native_read` exceptions fall back cleanly to the upstream `Reader.Read` implementation.
