[← Back to Repository Root](../../README.md) · [WAM](../README.md) · [QUICKSTART](QUICKSTART.md)

# B601-RS × FastWAM

> [!NOTE]
> **Status**: Standalone Public Repository — [`juxingyiwan/fastwam`](https://github.com/juxingyiwan/fastwam) · [HD Video Gallery](https://juxingyiwan.github.io/fastwam/)

This lightweight entry links directly to the maintained FastWAM repository to avoid duplicating source trees. See the full summary in [`docs/wall_x_and_fastwam.md`](../../docs/wall_x_and_fastwam.md).

## Technical Highlights

- Adapts Wan2.2-TI2V-5B + ActionDiT Mixture-of-Transformers to a 7-D base-frame EE-delta action (`[dp_x, dp_y, dp_z, dr_x, dr_y, dr_z, gripper_frac]`) anchored to fresh URDF FK feedback.
- Synchronous default execution with explicit Guided RTC and native homing bounds (qualitative deployment verification; no test-time search/MPC).
- `SOURCE_PROVENANCE.json` locks SHA-256 hashes for 94 audited core/runtime Python files; CPU regression suite: **432 passed**, 1 skipped, 2 subtests passed.

## Real-Robot Demonstrations (Guided RTC)

<table width="100%">
  <tr>
    <td width="33.3%" align="center">
      <a href="https://juxingyiwan.github.io/fastwam/#cube"><img src="../../assets/fastwam/fastwam-cube-rtc.gif" width="100%" alt="FastWAM cube to bowl"></a>
      <br><sub><b>Cube to Bowl</b> · RTC · 1× · <a href="https://juxingyiwan.github.io/fastwam/#cube">↗ HD</a></sub>
    </td>
    <td width="33.3%" align="center">
      <a href="https://juxingyiwan.github.io/fastwam/#pen"><img src="../../assets/fastwam/fastwam-pen-rtc.gif" width="100%" alt="FastWAM pen to box"></a>
      <br><sub><b>Pen to Box</b> · RTC · 1× · <a href="https://juxingyiwan.github.io/fastwam/#pen">↗ HD</a></sub>
    </td>
    <td width="33.3%" align="center">
      <a href="https://juxingyiwan.github.io/fastwam/#drawer"><img src="../../assets/fastwam/fastwam-drawer-rtc.gif" width="100%" alt="FastWAM cube into top drawer"></a>
      <br><sub><b>Cube into Top Drawer</b> · RTC · 1× · <a href="https://juxingyiwan.github.io/fastwam/#drawer">↗ HD</a></sub>
    </td>
  </tr>
</table>
