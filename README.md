<div align="center">

# ReBot B601-RS Embodied AI Stack

<p>
  Robot-Use Agents (RUA), iterative HIL-RL, world action models, and VLA control<br>
  unified on one encoder-zeroed <strong>Seeed ReBot B601-RS</strong> (6-DoF arm + 1-DoF gripper, 7-D action).
</p>

<p>
  <a href="https://github.com/juxingyiwan/rebot-b601-rs-stack/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/juxingyiwan/rebot-b601-rs-stack/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-475569?style=flat-square" alt="License"></a>
  <a href="https://github.com/Seeed-Projects/reBot-DevArm"><img src="https://img.shields.io/badge/Robot-Seeed_B601--RS-0F766E?style=flat-square" alt="Robot"></a>
  <a href="data/README.md"><img src="https://img.shields.io/badge/Data-LeRobot_v3.0-1D4ED8?style=flat-square" alt="Data"></a>
</p>

<p>
  <a href="README.zh-CN.md"><strong>中文</strong></a> |
  <a href="#agents">RUA</a> ·
  <a href="#evo-rlt">Evo-RLT (HIL-RL)</a> ·
  <a href="#wam">WAM</a> ·
  <a href="#vla">Wall-OSS-0.5 (VLA)</a> ·
  <a href="#benchmark">Benchmark</a> ·
  <a href="#packages">Packages</a> ·
  <a href="docs/architecture.md">Architecture</a>
</p>

</div>

| Paradigm | Stack | Key Outcome | Verification Scope |
| --- | --- | --- | --- |
| **RUA** | uni-robot-agent · XR-Harness | **3/3** each (pilot, Direct) | 0 demos · composite bulb-to-box |
| **HIL-RL** | Evo-RLT (RL-Token + Chunk AC) | **3/10 → 7/10** · **8/10 → 10/10** | 0%-HIL eval after offline re-training |
| **WAM** | Cosmos Policy · FastWAM | 3-task real-robot rollouts | Qualitative deployment · no search/MPC |
| **VLA** | Wall-OSS-0.5 (Flow RTC) | **8/10** bulb · **98.2%** LIBERO | Real-robot SFT + sim benchmarks |

<a id="uni-robot-agent"></a>
<a id="agents"></a>

## RUA — uni-robot-agent & XR-Harness

Zero-demo RUA integrations deployed on the same B601-RS station under Direct `clean` mode on the composite bulb-to-box task:

| Framework | Architecture & Isolation | Real-Robot Result & Notes |
| --- | --- | --- |
| **uni-robot-agent** | 3-process isolation on 1 RTX 3090 (B601 env server, standalone PyTorch Wall-OSS-0.5 Actor, Agent CLI); `+35/-10` upstream patch (`deferred_step_observation`) + `verified_mode0` shutdown | **3/3 (pilot)** in 19.2 min avg, 4.93M tok/run (97.7% cache hit); optional `clean_hybrid` smoke-tested 15.3 s |
| **XR-Harness** | Single-process decoupled RAP v3 gRPC adapter; 0 on-disk upstream edits (`4156958d`), lazy `MetaPathFinder` atomic snapshot patch (`xr_b601_platform_patch.py`), `--probe` default | **3/3 (pilot)** in 13.5 min avg, 3.21M tok/run (96.2% cache hit) — **-35% tokens**, -41% model time, -30% wall time |

<sub>Task: <i>"Unscrew the light bulb without letting it drop and place it inside the black rectangular box"</i> (<i>n</i>=3 per track, Direct <code>clean</code>, 0 robot demos). Both tracks share the same frontier VLM backbone and reasoning configuration (model identifier redacted); XR-Harness additionally invokes a local SAM3 segmentation service. End-to-end <code>clean_hybrid</code> task evaluation on uni-robot-agent is pending.</sub>

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <img src="assets/rua/rua_unscrew_bulb_to_box.gif" width="100%" alt="uni-robot-agent unscrew bulb and place into box">
      <br><sub><b>uni-robot-agent</b> · 19:26 run (59.1 s timelapse)</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/xr_harness/xr_harness_unscrew_bulb_to_box.gif" width="100%" alt="XR-Harness unscrew bulb and place into box">
      <br><sub><b>XR-Harness</b> · 11:29 run (41.0 s timelapse)</sub>
    </td>
  </tr>
</table>

**Docs:** [uni-robot-agent Package](rua/B601_RS_over_uni-robot-agent/README.md) · [uni-robot-agent Deep Dive](docs/rua_hybrid_agent.md) · [XR-Harness Package](rua/B601_RS_over_XR-Harness/README.md) · [XR-Harness Deep Dive](docs/xr_harness_b601.md)

<a id="evo-rlt"></a>

## Iterative Offline-to-Online HIL-RL — Evo-RLT

RL-Token + Chunk Actor-Critic post-training over dual-CAN human-in-the-loop (HIL) corrective data collection, followed by offline iterative re-training and **0%-HIL** fully autonomous evaluation:

| Aspect | Key Finding |
| --- | --- |
| **Autonomous Gains** | Cube2Box (Exp G2): **3/10 → 7/10** (drift +14.2% → +0.85%); ScrewBulb (`r01`): **8/10 → 10/10** using chunk-anchor relative arm actions |
| **Control-Loop Timing** | `defer_encoding` online replay (1.65 ms), lazy inference tokenization (55.6 → 1.54 ms, 36× faster), and `arm_startup_warmup` RTC generation isolation |
| **Contact-Safe Motivation** | 1:1 CAD dual-view projections and telemetry indicate shallow grasp drift raises an uncompensated motor-current lateral torque proxy **3.0×** (1.15 → 3.45 Nm, peak 7.86 Nm) |

<sub>Every round enforces <code>model_updates_during_recording=False</code> (no in-loop weight updates); Stage 4 is pure offline Chunk AC trained on sparse 0/1 terminal reward (no shaped contact rewards or <code>state.torq</code> logged in <code>r01</code>). ScrewBulb <code>r01</code> is an <i>n</i>=10 pilot (10 HIL corrective episodes, no HIL-DAgger baseline, post-RLT torque telemetry pending) running 30 Hz intra-chunk cadence with <code>rtc=false</code> (~11.4 Hz effective closed-loop, ~560 ms sync forward &gt; 333 ms 10-step chunk); Cube2Box runs <code>rtc=true</code>. Mechanics telemetry reflects 1 single 94.5 s SFT rollout (<i>n</i>=90 deep vs. <i>n</i>=249 shallow; <i>n</i>=1,429 is the 50-demo reference cluster).</sub>

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <img src="assets/evo_rlt/evo_rlt_cube2box_hil.gif" width="100%" alt="Evo-RLT Cube2Box HIL collection">
      <br><sub><b>Cube2Box HIL Collection</b> · Exp G2 <code>r02</code> · 1.5×</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/evo_rlt/evo_rlt_screw_bulb_hil.gif" width="100%" alt="Evo-RLT ScrewBulb HIL collection">
      <br><sub><b>ScrewBulb HIL Collection</b> · <code>r01</code> · 3×</sub>
    </td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td width="33.3%" align="center">
      <img src="assets/evo_rlt/fig0_bulb_damage_schematic_clean.png" width="100%" alt="E27 shell deformation front CAD schematic">
      <br><sub><b>E27 Shell Deformation</b> · front 1:1 CAD</sub>
    </td>
    <td width="33.3%" align="center">
      <img src="assets/evo_rlt/fig0_bulb_slip_schematic_clean.png" width="100%" alt="Open-side slip ejection side CAD schematic">
      <br><sub><b>Open-Side Slip Ejection</b> · side 1:1 CAD</sub>
    </td>
    <td width="33.3%" align="center">
      <img src="assets/evo_rlt/fig1_bulb_parasitic_wrench.png" width="100%" alt="Lateral joint-torque proxy telemetry">
      <br><sub><b>Lateral Torque Proxy</b> · uncompensated current est.</sub>
    </td>
  </tr>
</table>

<details>
<summary>Exp G1 → G2 iterative instability post-mortem (sawtooth jitter, spatial collapse &amp; drift)</summary>

- **Sawtooth jitter** (`beta=0.02`): ruled out human demo jitter; traced to a flat 70-D MLP Critic rewarding high-frequency ReLU noise (`actor_smooth_weight=0.5` removed jitter via constant-offset early lifting and was reverted).
- **Spatial collapse & chained drift**: early positive episodes collapsed to 1/5 of the offline `shoulder_pan` span, and chained warm-start amplified out-of-band error to +14.2%.
- **Clean recipe**: reverting to `beta=0.3`, 50:50 offline/online mix, clean baseline restart per round, and 6-grid spatial × rotation HIL collection cut drift to **+0.85%** and lifted 0%-HIL evaluation **3/10 → 7/10**.

</details>

**Docs:** [Package](vla+rl/B601_RS_over_Evo-RLT/README.md) · [Quickstart](vla+rl/B601_RS_over_Evo-RLT/QUICKSTART.md) · [Evo-RLT Deep Dive](docs/evo_rlt_deep_dive.md) · [Contact Mechanics](docs/evo_rlt_screw_bulb_mechanics.md)

<a id="wam"></a>

## World Action Models — Cosmos Policy & FastWAM

Qualitative real-robot deployment verification of two video-world-model action architectures using direct policy inference without test-time search or MPC (systematic *k*/*N* success-rate and chunk-latency benchmarks pending):

| Model | Backbone & Action Space | Deployment & Verification |
| --- | --- | --- |
| **Cosmos Policy** (Base Direct Policy) | Cosmos-Predict2-2B on 200 demos (85,973 frames, true t+16 future); 16×7 joint chunks, 5-step denoise, 8-step exec | Loopback HTTP split (`serial` pauses, 30 Hz intra-chunk target), `front_home`, Robot Init · 283 passed (49 suites) |
| **FastWAM** | Wan2.2-TI2V-5B + ActionDiT predicting 7-D base-frame EE-delta anchored to live measured FK | Guided RTC, SHA-256 provenance audit · **432** CPU regression tests |

<table width="100%">
  <tr>
    <td width="33.3%" align="center">
      <img src="assets/cosmos_policy/cosmos_cube_to_bowl.gif" width="100%" alt="Cosmos Policy cube to bowl">
      <br><sub><b>Cube to Bowl</b> · Cosmos Policy · 3×</sub>
    </td>
    <td width="33.3%" align="center">
      <img src="assets/cosmos_policy/cosmos_pen_to_box.gif" width="100%" alt="Cosmos Policy pen to box">
      <br><sub><b>Pen to Box</b> · Cosmos Policy · 3×</sub>
    </td>
    <td width="33.3%" align="center">
      <img src="assets/cosmos_policy/cosmos_cube_into_drawer.gif" width="100%" alt="Cosmos Policy cube into top drawer">
      <br><sub><b>Cube into Top Drawer</b> · Cosmos Policy · 3×</sub>
    </td>
  </tr>
</table>

<details>
<summary>Cosmos-Predict2-2B diagnostic future imagination (<i>t</i>+16, does not alter actions)</summary>

<p align="center">
  <img src="assets/cosmos_policy/cosmos_wam_future_drawer.gif" width="76%" alt="Cosmos Policy diagnostic future imagination">
  <br><sub><b>Diagnostic Future Prediction</b> · <i>t</i>+16 world-model rollout (visualization only)</sub>
</p>

</details>

<table width="100%">
  <tr>
    <td width="33.3%" align="center">
      <a href="https://juxingyiwan.github.io/fastwam/#cube"><img src="assets/fastwam/fastwam-cube-rtc.gif" width="100%" alt="FastWAM cube to bowl"></a>
      <br><sub><b>Cube to Bowl</b> · FastWAM RTC · 1× · <a href="https://juxingyiwan.github.io/fastwam/#cube">↗ HD</a></sub>
    </td>
    <td width="33.3%" align="center">
      <a href="https://juxingyiwan.github.io/fastwam/#pen"><img src="assets/fastwam/fastwam-pen-rtc.gif" width="100%" alt="FastWAM pen to box"></a>
      <br><sub><b>Pen to Box</b> · FastWAM RTC · 1× · <a href="https://juxingyiwan.github.io/fastwam/#pen">↗ HD</a></sub>
    </td>
    <td width="33.3%" align="center">
      <a href="https://juxingyiwan.github.io/fastwam/#drawer"><img src="assets/fastwam/fastwam-drawer-rtc.gif" width="100%" alt="FastWAM cube into top drawer"></a>
      <br><sub><b>Cube into Top Drawer</b> · FastWAM RTC · 1× · <a href="https://juxingyiwan.github.io/fastwam/#drawer">↗ HD</a></sub>
    </td>
  </tr>
</table>

**Docs:** [Cosmos Policy Package](wam/B601_RS_over_Cosmos-Policy/README.md) · [Cosmos Policy Guide](docs/cosmos_policy_b601.md) · [FastWAM Entry](wam/B601_RS_over_FastWAM/README.md) · [FastWAM Repo](https://github.com/juxingyiwan/fastwam)

<a id="vla"></a>

## Real-Time VLA — Wall-OSS-0.5

Flow RTC real-time chunking adapted to B601-RS for long-horizon light-bulb unscrewing under standard lighting and strong sunlight/glare, backed by simulation benchmarks: LIBERO **98.2%** and RoboTwin 2.0 **(5-task subset: Clean 78.0% / Rand 86.6%)**.

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <a href="https://juxingyiwan.github.io/wall-x/showcase.html#bulb"><img src="assets/wall_x/rebot_unscrew_the_light_bulb.gif" width="100%" alt="Wall-OSS-0.5 unscrew bulb standard lighting"></a>
      <br><sub><b>Unscrew Light Bulb</b> · Standard lighting · <a href="https://juxingyiwan.github.io/wall-x/showcase.html#bulb">↗ HD</a></sub>
    </td>
    <td width="50%" align="center">
      <a href="https://juxingyiwan.github.io/wall-x/showcase.html#bulb-lighting"><img src="assets/wall_x/rebot_unscrew_the_light_bulb_lighting.gif" width="100%" alt="Wall-OSS-0.5 unscrew bulb sunlight and glare"></a>
      <br><sub><b>Unscrew Light Bulb</b> · Sunlight &amp; glare · <a href="https://juxingyiwan.github.io/wall-x/showcase.html#bulb-lighting">↗ HD</a></sub>
    </td>
  </tr>
</table>

<details>
<summary>Flow RTC A/B comparison &amp; LIBERO training flow loss</summary>

<p align="center">
  <a href="https://juxingyiwan.github.io/wall-x/#rtc"><img src="assets/wall_x/rebot_walloss05_rtc_comparison.gif" width="72%" alt="Flow RTC on vs off comparison"></a>
  <br><sub><b>Flow RTC Comparison</b> · left: ON, right: OFF · <a href="https://juxingyiwan.github.io/wall-x/#rtc">↗ HD</a></sub>
</p>

<p align="center">
  <img src="assets/wall_x/libero_training_loss.png" width="72%" alt="LIBERO training flow loss">
  <br><sub><b>LIBERO Training Flow Loss</b> · Wall-OSS-0.5 init vs. Qwen2.5-VL-3B init</sub>
</p>

</details>

**Docs:** [Wall-OSS-0.5 Entry](vla/B601_RS_over_Wall-OSS-0.5/README.md) · [Wall-X Repo](https://github.com/juxingyiwan/wall-x)

<a id="benchmark"></a>

## Cross-Paradigm Benchmark — Light-Bulb Unscrewing

Same station comparing task scope, data requirements, outcomes, wall-clock speed, and compute / token overhead (no API pricing):

| Method | Task & Data | Success | Episode Time | Compute & Overhead |
| --- | --- | :---: | :---: | --- |
| **Wall-OSS-0.5**<br>VLA (SFT) | Unscrew to table (<i>n</i>=10)<br>50 demos (47k frames) | **80%**<br>(8/10) | **~40–47 s**<br>30 Hz loop | Train: 3× A800 × 17.1 h (~51.4 GPU·h)<br>Infer: 1× RTX 3090 (0 API tokens) |
| **Evo-RLT**<br>HIL-RL | Unscrew to table (<i>n</i>=10, pilot)<br>Reuse 50 + 10 HIL eps | **100%**<br>(10/10, 0%-HIL*) | **~48 s**<br>~11.4 Hz closed-loop† | Post-train: 1× RTX 3090 (~4.4 h)<br>Infer: 1× RTX 3090 (0 API tokens) |
| **uni-robot-agent**<br>RUA (Direct) | Drop-free into box (<i>n</i>=3)<br>0 demos (`clean`) | **3/3**<br>(pilot) | **19.2 min**<br>929 s / 207 s‡ | Train: 0<br>Infer: **4.93M** tok/run (97.7% cache) |
| **XR-Harness**<br>RUA (Direct + SAM3) | Drop-free into box (<i>n</i>=3)<br>0 demos (`clean`) | **3/3**<br>(pilot) | **13.5 min**<br>546 s / 261 s‡ | Train: 0<br>Infer: **3.21M** tok/run (96.2% cache) |

**Key trade-offs:**
- **Local VLA vs. HIL-RL**: Wall-OSS-0.5 is fastest (~40–47 s) and glare-robust with zero API tokens, while Evo-RLT adds 10 HIL episodes to lift autonomous eval 8/10 → 10/10 (pilot lacks HIL-DAgger baseline and post-RLT torque logs).
- **Zero-demo RUA**: both tracks solve the harder composite bulb-to-box task with 0 robot demos; pairing the same VLM with local SAM3 in XR-Harness cuts tokens **-35%**, model time **-41%**, wall time **-30%**, and requests -20%.

<sub>* Evo-RLT reports 0%-HIL fully autonomous evaluation after offline iterative re-training (<code>model_updates_during_recording=False</code>; Stage 4 is pure offline Chunk AC). † 30 Hz intra-chunk cadence, <code>rtc=false</code> (~560 ms sync forward &gt; 333 ms 10-step chunk). ‡ Model / tool time breakdown; both RUA tracks share the same frontier VLM backbone and reasoning configuration (model identifier redacted), and XR-Harness additionally calls a local SAM3 segmentation service. uni-robot-agent 19.2 min is the mean of the Dec 31 paired batch (16.00 / 20.85 / 20.70 min).</sub>

<a id="infrastructure"></a>

## Reproducible Perception & Safety Base

- **Dual-AprilTag 2D view alignment** ([`tools/apriltag_camera_align/`](tools/apriltag_camera_align/README.md)) — fixed-pixel web tool (no intrinsics, 3D SE(3), or hand-eye extrinsics in default mode) with 2D/3D threshold decoupling, runtime resolution switch, optical-flow fallback, and atomic backups (**130** pytest tests).
- **Shared control & data contract** ([`data/README.md`](data/README.md)) — LeRobot v3.0 (30 Hz), `q_phys = q_lerobot_cmd * [1, 1, -1, -1, -1, 1, 6]`, unified single-owner CAN lock (`B601_CAN_LOCK_PATH`), forward-swept `front_home`, and seeded 6-axis Robot Init perturbations.
- **Physical safety redlines** ([`SECURITY.md`](SECURITY.md)) — offline checks first, explicit `--allow-motion --operator-authorized` / `--execute --operator-authorized` gates, fail-closed `front_home` and gripper-stall abort, workload-tiered thermal envelopes (65°C Cosmos, 65/70°C Evo-RLT, 115/125/135°C uni-robot-agent / XR-Harness), and `verified_mode0` disable readback.

<a id="packages"></a>

## Packages & Repository Layout

| Package | Paradigm | Key Verified Result | Delivery |
| --- | --- | --- | --- |
| [`rua/B601_RS_over_uni-robot-agent`](rua/B601_RS_over_uni-robot-agent/README.md) | RUA | Direct `clean` **3/3 (pilot)**; `clean_hybrid` 15.3 s smoke test (`verified_mode0`) | Full (`patch + overlay`) |
| [`rua/B601_RS_over_XR-Harness`](rua/B601_RS_over_XR-Harness/README.md) | RUA · RAP v3 | Direct `clean` **3/3 (pilot)** (-35% tok / -41% model time); 17 offline tests | Full (`overlay + runtime patch`) |
| [`vla+rl/B601_RS_over_Evo-RLT`](vla+rl/B601_RS_over_Evo-RLT/README.md) | Iterative HIL-RL | Cube2Box **3/10 → 7/10**; ScrewBulb **8/10 → 10/10** (0%-HIL, *n*=10 pilot) | Full (`patch + overlay`) |
| [`wam/B601_RS_over_Cosmos-Policy`](wam/B601_RS_over_Cosmos-Policy/README.md) | WAM (Base Direct) | Qualitative 3-task rollouts (200 demos / 85,973 frames); 283 passed (49 suites) | Full (`patch + overlay`) |
| [`wam/B601_RS_over_FastWAM`](wam/B601_RS_over_FastWAM/README.md) | WAM | Qualitative 3-task Guided RTC demos; **432** CPU regression tests | [Standalone Repo](https://github.com/juxingyiwan/fastwam) |
| [`vla/B601_RS_over_Wall-OSS-0.5`](vla/B601_RS_over_Wall-OSS-0.5/README.md) | VLA & Flow RTC | Bulb unscrewing (standard & glare); LIBERO **98.2%** / RoboTwin 5-task subset | [Standalone Repo](https://github.com/juxingyiwan/wall-x) |
| [`tools/apriltag_camera_align`](tools/apriltag_camera_align/README.md) | Perception Tool | Dual-tag fixed-pixel 2D view alignment web app; **130** pytest tests | Standalone tool |

```text
rua/ · vla+rl/ · wam/ · vla/             # Paradigms (patch + overlay + config.sh, or standalone entry)
tools/apriltag_camera_align/             # Dual-AprilTag fixed-pixel 2D view alignment web app
data/README.md · docs/                   # Shared B601-RS contract, architecture & deep-dive reports
assets/ · scripts/audit_repo.py          # Curated media & automated spec / sanitization / link audit
REPO_SPEC.md · SECURITY.md · NOTICE.md   # Governance, physical robot safety & 3-tier license notices
```

Run the repository audit locally before contributing (see [CONTRIBUTING.md](CONTRIBUTING.md)):

```bash
python scripts/audit_repo.py
```

## Citation & Attribution

```bibtex
@software{rebot_b601_rs_stack_2026,
  author = {juxingyiwan},
  title  = {ReBot B601-RS Embodied AI Stack},
  year   = {2026},
  url    = {https://github.com/juxingyiwan/rebot-b601-rs-stack}
}
```

Built on [`MINT-SJTU/Evo-RLT`](https://github.com/MINT-SJTU/Evo-RLT), [`Open-RUA/uni-robot-agent`](https://github.com/Open-RUA/uni-robot-agent), [`X-Square-Robot/xr-harness`](https://github.com/X-Square-Robot/xr-harness), [`NVlabs/cosmos-policy`](https://github.com/NVlabs/cosmos-policy), [`X-Square-Robot/wall-x`](https://github.com/X-Square-Robot/wall-x), [`yuantianyuan01/FastWAM`](https://github.com/yuantianyuan01/FastWAM), [`Seeed-Projects/reBot-DevArm`](https://github.com/Seeed-Projects/reBot-DevArm), and [`huggingface/lerobot`](https://github.com/huggingface/lerobot). Original code, tools, and docs are licensed under Apache-2.0 ([LICENSE](LICENSE)); upstream patches follow each upstream license (Apache-2.0 / MIT); third-party weights and datasets are not redistributed. See [NOTICE.md](NOTICE.md).
