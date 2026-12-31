[← Back to Repository Root](../README.md)

# Wall-X (Wall-OSS-0.5) & FastWAM on ReBot B601-RS

These two tracks are maintained as standalone, CI-verified public repositories with full-resolution video galleries on GitHub Pages. This document summarizes their technical contributions and verified results.

## 1. Wall-X (Wall-OSS-0.5): VLA Alignment, RTC & Multi-Benchmark Validation

- **Repository**: [`juxingyiwan/wall-x`](https://github.com/juxingyiwan/wall-x) (built on [`X-Square-Robot/wall-x`](https://github.com/X-Square-Robot/wall-x) `ce2a1ae`)
- **Video Showcase**: [juxingyiwan.github.io/wall-x/showcase.html](https://juxingyiwan.github.io/wall-x/showcase.html)

### 1.1 Real-Time Chunking (Flow RTC) & Real-Robot Deployment

Wall-OSS-0.5 is adapted to the encoder-zeroed 6-DoF arm + 1-DoF gripper (7-D action) B601-RS with Flow RTC for smooth cross-chunk execution (we also fixed a minor train/infer virtual-channel padding mismatch in the pinned `ce2a1ae` baseline; details live in [`juxingyiwan/wall-x`](https://github.com/juxingyiwan/wall-x)).

<p align="center">
  <a href="https://juxingyiwan.github.io/wall-x/#rtc"><img src="../assets/wall_x/rebot_walloss05_rtc_comparison.gif" width="76%" alt="Flow RTC comparison"></a>
  <br><sub><b>Flow RTC Comparison</b> · left: ON, right: OFF · <a href="https://juxingyiwan.github.io/wall-x/#rtc">↗ HD</a></sub>
</p>

### 1.2 Real-Robot Tasks & Long-Horizon Lighting Robustness

- **Long-horizon bulb unscrewing** (50 demos, 47,093 frames @ 30 Hz, 12 epochs, effective batch 96, step 5892): **8/10** (80%, *n*=10) under standard indoor lighting, plus qualitative robustness rollouts under strong direct sunlight, shadow, and glare perturbation.
- **3-task tabletop joint policy** (12 epochs, effective batch 64, 16,000 updates): *"Grasp the cube to the bowl"*, *"Grasp the pen to the box"*, *"Grasp the cube into the closed top drawer"*.

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <a href="https://juxingyiwan.github.io/wall-x/showcase.html#bulb"><img src="../assets/wall_x/rebot_unscrew_the_light_bulb.gif" width="100%" alt="Unscrew bulb standard lighting"></a>
      <br><sub><b>Unscrew Light Bulb</b> · Standard lighting · <a href="https://juxingyiwan.github.io/wall-x/showcase.html#bulb">↗ HD</a></sub>
    </td>
    <td width="50%" align="center">
      <a href="https://juxingyiwan.github.io/wall-x/showcase.html#bulb-lighting"><img src="../assets/wall_x/rebot_unscrew_the_light_bulb_lighting.gif" width="100%" alt="Unscrew bulb sunlight and glare"></a>
      <br><sub><b>Unscrew Light Bulb</b> · Sunlight &amp; glare · <a href="https://juxingyiwan.github.io/wall-x/showcase.html#bulb-lighting">↗ HD</a></sub>
    </td>
  </tr>
</table>

### 1.3 Simulation Benchmarks (LIBERO & RoboTwin 2.0 5-Task Subset)

LIBERO (full-parameter fine-tuning, effective batch 128, seed 10222, 30K cosine schedule evaluated at 25K; 50 trials/task × 10 tasks × 4 suites = 2,000 trials each):

| Suite | Wall-OSS-0.5 Init | Qwen2.5-VL-3B Init |
| --- | :---: | :---: |
| Spatial | 98.8% (494/500) | 98.2% (491/500) |
| Object | 99.6% (498/500) | 100.0% (500/500) |
| Goal | 98.4% (492/500) | 98.8% (494/500) |
| Long | 96.0% (480/500) | 94.6% (473/500) |
| **Overall** | **98.2%** (1964/2000) | 97.9% (1958/2000) |

<p align="center">
  <img src="../assets/wall_x/libero_training_loss.png" width="76%" alt="LIBERO training flow loss">
  <br><sub><b>LIBERO Training Flow Loss</b> · robot-pretrained Wall-OSS-0.5 converges faster; both inits reach comparable final success</sub>
</p>

RoboTwin 2.0 (5-task subset — 5 tasks out of the full benchmark, 50 clean + 500 randomized demos/task = 2,750 total, effective batch 256, 30K updates, 100 expert-valid trials per task & condition):

| Task | Clean | Randomized |
| --- | :---: | :---: |
| `open_microwave` | 67/100 | 85/100 |
| `click_bell` | 71/100 | 92/100 |
| `stack_blocks_three` | 79/100 | 78/100 |
| `place_shoe` | 97/100 | 96/100 |
| `put_object_cabinet` | 76/100 | 82/100 |
| **5-Task Subset Mean** | **78.0%** (390/500) | **86.6%** (433/500) |

**Observations & unverified hypotheses**: Randomized demos account for **90.8%** of training frames (unbalanced sampling), and evaluation scenes are not paired across conditions; `open_microwave` (+18 pp) and `click_bell` (+21 pp) account for 7.8 pp of the 8.6 pp mean gap (91%). Controlled balanced-sampling and paired-seed ablations have not been run to isolate causal attribution.

## 2. FastWAM: Base Direct Policy World Action Model with 7-D EE-Delta & Guided RTC

- **Repository**: [`juxingyiwan/fastwam`](https://github.com/juxingyiwan/fastwam) (based on [`yuantianyuan01/FastWAM`](https://github.com/yuantianyuan01/FastWAM) `7faa711`)
- **Video Showcase**: [juxingyiwan.github.io/fastwam](https://juxingyiwan.github.io/fastwam/)

> [!NOTE]
> **Verification positioning**: Real-robot demonstrations are qualitative deployment verification using direct policy inference without test-time search or MPC; systematic *k*/*N* success-rate and chunk-latency benchmarks are pending.

### Technical Highlights

- **Action & Observation Contract**: adapts Wan2.2-TI2V-5B + ActionDiT Mixture-of-Transformers to a 7-D base-frame end-effector delta action (`[dp_x, dp_y, dp_z, dr_x, dr_y, dr_z, gripper_frac]`) anchored to fresh measured URDF FK feedback, with dual-camera 224×448 tiled visual input.
- **Execution**: synchronous default with explicit Guided RTC option and native homing bounds (`experiments/b601/NATIVE_HOMING.md`).
- **Provenance & Validation**: `SOURCE_PROVENANCE.json` locks SHA-256 hashes for 94 audited core/runtime Python files; `python scripts/check_submission.py` verifies 977 files / 101 local links with 0 errors; CPU regression suite: **432 passed**, 1 skipped, 2 subtests passed (95.13 s).

<table width="100%">
  <tr>
    <td width="33.3%" align="center">
      <a href="https://juxingyiwan.github.io/fastwam/#cube"><img src="../assets/fastwam/fastwam-cube-rtc.gif" width="100%" alt="FastWAM cube to bowl"></a>
      <br><sub><b>Cube to Bowl</b> · RTC · 1× · <a href="https://juxingyiwan.github.io/fastwam/#cube">↗ HD</a></sub>
    </td>
    <td width="33.3%" align="center">
      <a href="https://juxingyiwan.github.io/fastwam/#pen"><img src="../assets/fastwam/fastwam-pen-rtc.gif" width="100%" alt="FastWAM pen to box"></a>
      <br><sub><b>Pen to Box</b> · RTC · 1× · <a href="https://juxingyiwan.github.io/fastwam/#pen">↗ HD</a></sub>
    </td>
    <td width="33.3%" align="center">
      <a href="https://juxingyiwan.github.io/fastwam/#drawer"><img src="../assets/fastwam/fastwam-drawer-rtc.gif" width="100%" alt="FastWAM cube into top drawer"></a>
      <br><sub><b>Cube into Top Drawer</b> · RTC · 1× · <a href="https://juxingyiwan.github.io/fastwam/#drawer">↗ HD</a></sub>
    </td>
  </tr>
</table>
