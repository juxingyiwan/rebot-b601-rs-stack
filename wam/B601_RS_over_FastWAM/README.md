[← Back to Repository Root](../../README.md) · [WAM](../README.md) · [QUICKSTART](QUICKSTART.md)

# B601-RS × FastWAM (Lightweight Entry)

> **Status**: Standalone Public Repository — [`juxingyiwan/fastwam`](https://github.com/juxingyiwan/fastwam) · [HD Video Gallery](https://juxingyiwan.github.io/fastwam/)

This lightweight entry links directly to the maintained `FastWAM` repository to avoid duplicating source trees. See the full summary in [`docs/wall_x_and_fastwam.md`](../../docs/wall_x_and_fastwam.md).

## Technical Highlights

- Adapts `Wan2.2-TI2V-5B` + `ActionDiT` Mixture-of-Transformers to a **7-D base-frame EE-delta action** (`[dp_x, dp_y, dp_z, dr_x, dr_y, dr_z, gripper_frac]`) anchored to fresh URDF FK feedback.
- Synchronous default execution with explicit **Guided RTC** and native homing bounds.
- `SOURCE_PROVENANCE.json` locks SHA-256 hashes for `94` audited core/runtime Python files; CPU regression suite: **`432 passed, 1 skipped, 2 subtests passed`**.

## Real-Robot Demonstrations (Guided RTC)

| `Grasp the cube to the bowl` | `Grasp the pen to the box` | `Grasp the cube into the closed top drawer` |
| :---: | :---: | :---: |
| [![FastWAM cube](../../assets/fastwam/fastwam-cube-rtc.gif)](https://juxingyiwan.github.io/fastwam/#cube) | [![FastWAM pen](../../assets/fastwam/fastwam-pen-rtc.gif)](https://juxingyiwan.github.io/fastwam/#pen) | [![FastWAM drawer](../../assets/fastwam/fastwam-drawer-rtc.gif)](https://juxingyiwan.github.io/fastwam/#drawer) |
