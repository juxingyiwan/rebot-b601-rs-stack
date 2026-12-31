[← Back to Repository Root](../../README.md) · [VLA](../README.md) · [QUICKSTART](QUICKSTART.md)

# B601-RS × Wall-OSS-0.5

> [!NOTE]
> **Status**: Standalone Public Repository — [`juxingyiwan/wall-x`](https://github.com/juxingyiwan/wall-x) · [HD Video Showcase](https://juxingyiwan.github.io/wall-x/showcase.html)

This lightweight entry links directly to the maintained Wall-X repository to avoid duplicating source trees. See the full summary in [`docs/wall_x_and_fastwam.md`](../../docs/wall_x_and_fastwam.md).

## Technical Highlights

- **Flow RTC & long-horizon bulb unscrewing**: **8/10** under standard lighting, plus qualitative robustness rollouts under strong direct sunlight, shadow, and glare perturbation.
- **Simulation benchmarks**: LIBERO **98.2%** (Wall-OSS-0.5) vs. 97.9% (Qwen2.5-VL-3B); RoboTwin 2.0 (5-task subset): Clean **78.0%** / Randomized **86.6%**.

## Real-Robot Demonstrations

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <a href="https://juxingyiwan.github.io/wall-x/showcase.html#bulb"><img src="../../assets/wall_x/rebot_unscrew_the_light_bulb.gif" width="100%" alt="Unscrew bulb standard lighting"></a>
      <br><sub><b>Unscrew Light Bulb</b> · Standard lighting · <a href="https://juxingyiwan.github.io/wall-x/showcase.html#bulb">↗ HD</a></sub>
    </td>
    <td width="50%" align="center">
      <a href="https://juxingyiwan.github.io/wall-x/showcase.html#bulb-lighting"><img src="../../assets/wall_x/rebot_unscrew_the_light_bulb_lighting.gif" width="100%" alt="Unscrew bulb sunlight and glare"></a>
      <br><sub><b>Unscrew Light Bulb</b> · Sunlight &amp; glare · <a href="https://juxingyiwan.github.io/wall-x/showcase.html#bulb-lighting">↗ HD</a></sub>
    </td>
  </tr>
</table>

<p align="center">
  <a href="https://juxingyiwan.github.io/wall-x/#rtc"><img src="../../assets/wall_x/rebot_walloss05_rtc_comparison.gif" width="76%" alt="Flow RTC comparison"></a>
  <br><sub><b>Flow RTC Comparison</b> · left: ON, right: OFF · <a href="https://juxingyiwan.github.io/wall-x/#rtc">↗ HD</a></sub>
</p>
