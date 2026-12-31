<div align="center">

# ReBot B601-RS Embodied AI Stack

<p>
  Iterative real-robot HIL-RL, Robot-Use Agents (RUA), world action models, and VLA control<br>
  unified on one encoder-zeroed <strong>Seeed ReBot B601-RS</strong> (6-DoF arm + 1-DoF gripper, 7-D action).
</p>

<p>
  <a href="https://github.com/juxingyiwan/rebot-b601-rs-stack/actions/workflows/ci.yml"><img src="https://github.com/juxingyiwan/rebot-b601-rs-stack/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-3B82F6?style=flat" alt="License"></a>
  <a href="https://github.com/Seeed-Projects/reBot-DevArm"><img src="https://img.shields.io/badge/Robot-Seeed%20B601--RS-10B981?style=flat" alt="Robot"></a>
  <a href="REPO_SPEC.md"><img src="https://img.shields.io/badge/Spec-Patch%20%2B%20Overlay-6366F1?style=flat" alt="Spec"></a>
  <a href="data/README.md"><img src="https://img.shields.io/badge/Data-LeRobot%20v3.0-F59E0B?style=flat" alt="Data"></a>
</p>

<p>
  <a href="README.zh-CN.md"><strong>中文</strong></a> ·
  <a href="#agents">RUA</a> ·
  <a href="#evo-rlt">Evo-RLT</a> ·
  <a href="#wam">World Action Models</a> ·
  <a href="#vla">Wall-OSS-0.5</a> ·
  <a href="#benchmark">Benchmark</a> ·
  <a href="#packages">Packages</a> ·
  <a href="docs/architecture.md">Architecture</a>
</p>

</div>

<a id="uni-robot-agent"></a>
<a id="agents"></a>

## RUA — uni-robot-agent & XR-Harness

Two zero-demo **RUA** stacks deployed on the same encoder-zeroed **Seeed ReBot B601-RS** using the **same frontier VLM backbone and reasoning configuration** (model identifier redacted); **`XR-Harness`** additionally invokes a local **`SAM3`** visual segmentation service (both **`3/3 (pilot)`** in Direct `clean` mode on the composite bulb-to-box task):

- **`uni-robot-agent`** — three-process isolation on a single **RTX 3090** (B601 Environment Server, standalone zero-dependency pure-PyTorch `Wall-OSS-0.5` Actor service, and Agent CLI) with **`+35 / -10`** minimal upstream patch (`deferred_step_observation`) and **`verified_mode0`** shutdown. Direct `clean` achieved **`3/3 (pilot)`** (`0` robot demos); `clean_hybrid + Wall-OSS-0.5` completed a **`15.3 s`** live integration smoke test (end-to-end hybrid task evaluation pending).
- **`XR-Harness`** — single-process decoupled **RAP v3 gRPC** adapter with zero on-disk upstream edits (`4156958d`), lazy `MetaPathFinder` atomic snapshot alignment (`xr_b601_platform_patch.py`), and safe-by-default `--probe` launcher. Direct `clean` achieved **`3/3 (pilot)`** (`-35%` tokens, `-41%` model time, `-30%` wall time vs `uni-robot-agent`).

> *"Unscrew the light bulb without letting it drop and place it inside the black rectangular box."* — Direct `clean` zero-fault closed-loop runs (`pilot`, `n=3` each).

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <strong><code>uni-robot-agent</code></strong> · <code>19:26 run (59.1 s timelapse)</code><br><br>
      <img src="assets/rua/rua_unscrew_bulb_to_box.gif" width="100%" alt="uni-robot-agent unscrew bulb and place into box">
    </td>
    <td width="50%" align="center">
      <strong><code>XR-Harness</code></strong> · <code>11:29 run (41.0 s timelapse)</code><br><br>
      <img src="assets/xr_harness/xr_harness_unscrew_bulb_to_box.gif" width="100%" alt="XR-Harness unscrew bulb and place into box">
    </td>
  </tr>
</table>

[uni-robot-agent Package](rua/B601_RS_over_uni-robot-agent/README.md) · [uni-robot-agent Deep Dive](docs/rua_hybrid_agent.md) · [XR-Harness Package](rua/B601_RS_over_XR-Harness/README.md) · [XR-Harness Deep Dive](docs/xr_harness_b601.md)

<a id="evo-rlt"></a>

## Iterative Offline-to-Online HIL-RL — Evo-RLT

**RL-Token + Chunk Actor-Critic** post-training over dual-CAN human-in-the-loop (HIL) corrective data collection (`model_updates_during_recording=False`), followed by offline iterative re-training and **`0%`-HIL fully autonomous evaluation**:

- **Autonomous evaluation after HIL re-training** — **`Cube2Box`** (`"Grasp the cube to the bowl"`) improved **`3/10 → 7/10`** (`n=10`, Exp G2, out-of-band drift cut `+14.2% → +0.85%`); **`ScrewBulb`** reached **`10/10`** (`r01`, `n=10` pilot, **`0%`-HIL autonomous eval** after `10` HIL corrective episodes, no HIL-DAgger baseline) from **`8/10`** (`Wall-OSS-0.5` SFT) using chunk-anchor relative arm actions.
- **Control loop timing** — `defer_encoding` online replay (**`1.65 ms`**), unconditional lazy inference tokenization (**`55.6 → 1.54 ms`**, `36×` faster), and `arm_startup_warmup` RTC generation isolation (`Cube2Box`: `rtc=true`; **`ScrewBulb`**: `30 Hz` intra-chunk cadence, **`rtc=false`**, **`~11.4 Hz`** effective closed-loop rate because `~560 ms` sync forward > `333 ms` 10-step chunk).
- **Contact-safe mechanics motivation** — 1:1 CAD dual-view projections and **`1` `94.5 s` evaluation rollout** (`n=90` deep vs `n=249` shallow; `n=1,429` refers to the `50`-demo reference cluster) show shallow grasp drift raises an uncompensated motor-current-estimated lateral joint-torque proxy **`3.0×`** (`1.15 → 3.45 Nm`, peak **`7.86 Nm`**).

| `Cube2Box` HIL Collection (Exp G2 `r02`, `1.5×`) | `ScrewBulb` HIL Collection (`r01`, `3×`) |
| :---: | :---: |
| ![Evo-RLT Cube2Box HIL](assets/evo_rlt/evo_rlt_cube2box_hil.gif) | ![Evo-RLT ScrewBulb HIL](assets/evo_rlt/evo_rlt_screw_bulb_hil.gif) |

**Contact mechanics & motor-torque proxy analysis:**

| E27 Shell Deformation (Front CAD) | Open-Side Slip Ejection (Side CAD) | Lateral Joint-Torque Proxy |
| :---: | :---: | :---: |
| ![E27 deformation schematic](assets/evo_rlt/fig0_bulb_damage_schematic_clean.png) | ![Bulb slip schematic](assets/evo_rlt/fig0_bulb_slip_schematic_clean.png) | ![Lateral joint-torque proxy telemetry](assets/evo_rlt/fig1_bulb_parasitic_wrench.png) |

<details>
<summary>Exp G1 → G2 iterative instability post-mortem (sawtooth jitter, spatial collapse & drift)</summary>

- **Sawtooth jitter (`beta=0.02`)**: ruled out human demo jitter; traced to a flat 70-D MLP Critic rewarding high-frequency ReLU noise (`actor_smooth_weight=0.5` removed jitter via constant-offset early lifting and was reverted).
- **Spatial collapse & chained drift**: early positive episodes collapsed to `1/5` of the offline `pan` span, and chained warm-start amplified OOB error to `+14.2%`.
- **Clean recipe**: reverting to `beta=0.3`, `50:50` offline/online mix, clean baseline restart per round, and 6-grid spatial/rotation HIL collection cut OOB drift to **`+0.85%`** and lifted `0%`-HIL evaluation **`3/10 → 7/10`**.

</details>

[Package](vla+rl/B601_RS_over_Evo-RLT/README.md) · [Quickstart](vla+rl/B601_RS_over_Evo-RLT/QUICKSTART.md) · [Evo-RLT Deep Dive](docs/evo_rlt_deep_dive.md) · [Contact Mechanics](docs/evo_rlt_screw_bulb_mechanics.md)

<a id="wam"></a>

## World Action Models — Cosmos Policy & FastWAM

Two video-world-model action architectures qualitatively verified on the same encoder-zeroed **6-DoF arm + 1-DoF gripper** (direct policy inference without test-time search/MPC; systematic `k/N` success-rate and chunk-latency benchmarks pending):

- **`Cosmos Policy` (Base Direct Policy)** — `Cosmos-Predict2-2B` trained on `200` tabletop demos (`85,973` frames, true `t+16` future observations) with `16×7` joint chunks, `5`-step denoising, `8`-step exec (`serial` HTTP pauses between chunks, `30 Hz` intra-chunk target), loopback HTTP server/client split, `front_home`, and deterministic `Robot Init` perturbation.
- **`FastWAM`** — `Wan2.2-TI2V-5B` + `ActionDiT` predicting `7`-D base-frame EE-delta anchored to live measured FK, with Guided RTC, SHA-256 provenance audit, and **`432`** CPU regression tests.

**Cosmos Policy (Base Direct Policy, `3×`):**

| `Grasp the cube to the bowl` | `Grasp the pen to the box` | `Grasp the cube into the closed top drawer` |
| :---: | :---: | :---: |
| ![Cosmos Policy cube to bowl](assets/cosmos_policy/cosmos_cube_to_bowl.gif) | ![Cosmos Policy pen to box](assets/cosmos_policy/cosmos_pen_to_box.gif) | ![Cosmos Policy cube into drawer](assets/cosmos_policy/cosmos_cube_into_drawer.gif) |

<details>
<summary>Cosmos-Predict2-2B diagnostic future imagination (`t+16`, does not alter actions)</summary>

![Cosmos Policy WAM future prediction](assets/cosmos_policy/cosmos_wam_future_drawer.gif)

</details>

**FastWAM (Guided RTC, `1×`):**

| `Grasp the cube to the bowl` | `Grasp the pen to the box` | `Grasp the cube into the closed top drawer` |
| :---: | :---: | :---: |
| [![FastWAM cube](assets/fastwam/fastwam-cube-rtc.gif)](https://juxingyiwan.github.io/fastwam/#cube) | [![FastWAM pen](assets/fastwam/fastwam-pen-rtc.gif)](https://juxingyiwan.github.io/fastwam/#pen) | [![FastWAM drawer](assets/fastwam/fastwam-drawer-rtc.gif)](https://juxingyiwan.github.io/fastwam/#drawer) |

[Cosmos Policy Package](wam/B601_RS_over_Cosmos-Policy/README.md) · [Cosmos Policy Guide](docs/cosmos_policy_b601.md) · [FastWAM Entry](wam/B601_RS_over_FastWAM/README.md) · [FastWAM Repo](https://github.com/juxingyiwan/fastwam)

<a id="vla"></a>

## Real-Time VLA — Wall-OSS-0.5

Flow RTC real-time chunking and **6-DoF arm + 1-DoF gripper (`7`-D action)** B601-RS deployment for long-horizon light-bulb unscrewing under standard lighting and strong sunlight/glare, backed by benchmark validation (**LIBERO `98.2%`**, **RoboTwin 2.0 (5-task subset, Clean `78.0%` / Rand `86.6%`)**).

| Unscrew Light Bulb (Standard) | Unscrew Light Bulb (Sunlight & Glare) |
| :---: | :---: |
| [![Unscrew bulb standard](assets/wall_x/rebot_unscrew_the_light_bulb.gif)](https://juxingyiwan.github.io/wall-x/showcase.html#bulb) | [![Unscrew bulb lighting](assets/wall_x/rebot_unscrew_the_light_bulb_lighting.gif)](https://juxingyiwan.github.io/wall-x/showcase.html#bulb-lighting) |

<details>
<summary>Flow RTC A/B comparison & LIBERO training flow loss</summary>

| Flow RTC (left: ON, right: OFF) | LIBERO Training Flow Loss |
| :---: | :---: |
| [![Flow RTC](assets/wall_x/rebot_walloss05_rtc_comparison.gif)](https://juxingyiwan.github.io/wall-x/#rtc) | ![LIBERO training flow loss](assets/wall_x/libero_training_loss.png) |

</details>

[Wall-OSS-0.5 Entry](vla/B601_RS_over_Wall-OSS-0.5/README.md) · [Wall-X Repo](https://github.com/juxingyiwan/wall-x)

<a id="benchmark"></a>

## Cross-Paradigm Benchmark — Light-Bulb Unscrewing

Same encoder-zeroed **Seeed ReBot B601-RS** platform comparing data requirements, task scope, real-robot outcomes, wall-clock speed, and training compute / inference token overhead (no API pricing):

| Paradigm / Method | Task Scope | Data | Success | Episode Time (Model / Tool) | Training Compute / Inference Overhead | Engineering Trade-off |
| --- | --- | :---: | :---: | :---: | --- | --- |
| **VLA (SFT)**<br>`Wall-OSS-0.5` | Unscrew & place on table (`n=10`) | `50` demos<br>(`47k` frames) | **`80%`**<br>(`8/10`) | **`~40–47 s`**<br>(`30 Hz` loop) | Train: `3× A800 × 17.1 h` (`~51.4 GPU·h`)<br>Infer: `1× RTX 3090` (`0` API tokens) | Fastest & glare-robust; SFT shows shallow-grasp drift & torque-proxy rise |
| **VLA + Iterative HIL-RL**<br>`Evo-RLT` | Unscrew & place on table (`n=10`, pilot) | Reuse `50`<br>+ **`10` HIL** | **`100%`**<br>(`10/10`, `0%`-HIL*) | **`~48 s`**<br>(`30 Hz` intra-chunk / `~11.4 Hz` closed-loop, `rtc=false`) | Post-train: `1× RTX 3090 ~4.4 h`<br>Infer: `1× RTX 3090` (`0` API tokens) | Local zero-token execution; pilot lacks HIL-DAgger baseline & post-RLT torque log |
| **RUA**<br>`uni-robot-agent` *(Direct)* | Unscrew drop-free & place in black box (`n=3`) | **`0` demos**<br>(Direct `clean`) | **`3/3 (pilot)`** | **`19.2 min`**<br>(`929 s` / `207 s`) | Train: `0`<br>Infer: **`4.93M` tok/run** (cache **`97.7%`**) | Zero-demo composite task; VLM reasoning dominates latency (`81%` of run) |
| **RUA**<br>`XR-Harness` *(Direct + SAM3)* | Unscrew drop-free & place in black box (`n=3`) | **`0` demos**<br>(Direct `clean`) | **`3/3 (pilot)`** | **`13.5 min`**<br>(`546 s` / `261 s`) | Train: `0`<br>Infer: **`3.21M` tok/run** (cache **`96.2%`**) | Same VLM + local `SAM3`: **`-35%` tokens, `-41%` model time, `-30%` wall time, `-20%` reqs** |

<sub>* <code>Evo-RLT</code> reports <strong><code>0%</code>-HIL fully autonomous evaluation</strong> after offline iterative re-training on HIL corrective data (<code>model_updates_during_recording=False</code>; Stage 4 is pure offline Chunk AC). Both RUA tracks share the <strong>same frontier VLM backbone and reasoning configuration</strong> (model identifier redacted); <code>XR-Harness</code> additionally calls a local <code>SAM3</code> segmentation service. <code>uni-robot-agent</code> <code>19.2 min</code> is the mean of the paired Dec 31 batch (<code>16.00 / 20.85 / 20.70 min</code>).</sub>

<a id="infrastructure"></a>

## Reproducible Perception & Safety Base

- **Dual-AprilTag fixed-pixel 2D view alignment** ([`tools/apriltag_camera_align/`](tools/apriltag_camera_align/README.md)) — fixed-pixel web tool (no intrinsics/SE(3)/hand-eye extrinsics in default mode) with 2D/3D threshold decoupling, runtime resolution switch, optical-flow fallback, and atomic backups (**`130`** pytest tests).
- **Shared 6-DoF arm + 1-DoF gripper contract** ([`data/README.md`](data/README.md)) — `LeRobot v3.0` (`30 Hz`), `q_phys = q_lerobot_cmd * [1,1,-1,-1,-1,1,6]`, unified single-owner CAN lock (`B601_CAN_LOCK_PATH`), forward-swept `front_home`, and seeded 6-axis `Robot Init` perturbations.
- **Physical safety redlines** ([`SECURITY.md`](SECURITY.md)) — offline checks first, explicit `--allow-motion --operator-authorized` / `--execute --operator-authorized` gates, fail-closed `front_home`/gripper stall handling, **workload-tiered thermal envelopes** (`65°C` Cosmos, `65/70°C` Evo-RLT, `115/125/135°C` `uni-robot-agent` / `XR-Harness`), and **`verified_mode0`** disable verification.

<a id="packages"></a>

## Packages & Repository Layout

| Package | Paradigm | Key Verified Result | Delivery |
| --- | --- | --- | --- |
| [`vla+rl/B601_RS_over_Evo-RLT`](vla+rl/B601_RS_over_Evo-RLT/README.md) | Iterative HIL-RL | `Cube2Box` `3/10 → 7/10`; `ScrewBulb` `8/10 → 10/10` (`0%`-HIL eval, `n=10` pilot) | Full (`patch + overlay`) |
| [`rua/B601_RS_over_uni-robot-agent`](rua/B601_RS_over_uni-robot-agent/README.md) | RUA | `uni-robot-agent`: Direct `clean` `3/3 (pilot)`; `clean_hybrid` `15.3 s` smoke test (`verified_mode0`) | Full (`patch + overlay`) |
| [`rua/B601_RS_over_XR-Harness`](rua/B601_RS_over_XR-Harness/README.md) | RUA · RAP v3 | `XR-Harness`: Direct `clean` `3/3 (pilot)` (`-35%` tok / `-41%` model time); `17` offline tests | Full (`overlay + runtime patch`) |
| [`wam/B601_RS_over_Cosmos-Policy`](wam/B601_RS_over_Cosmos-Policy/README.md) | WAM (Base Direct Policy) | Qualitative 3-task rollouts (`200` demos / `85,973` frames); `283` passed (`49` suites) | Full (`patch + overlay`) |
| [`wam/B601_RS_over_FastWAM`](wam/B601_RS_over_FastWAM/README.md) | World Action Model | Qualitative 3-task RTC demos; `432` CPU regression tests | [Standalone Repo](https://github.com/juxingyiwan/fastwam) |
| [`vla/B601_RS_over_Wall-OSS-0.5`](vla/B601_RS_over_Wall-OSS-0.5/README.md) | VLA Fine-Tuning & RTC | Bulb unscrewing (standard & glare); LIBERO `98.2%` / RoboTwin `5`-task subset | [Standalone Repo](https://github.com/juxingyiwan/wall-x) |
| [`tools/apriltag_camera_align`](tools/apriltag_camera_align/README.md) | Perception Reproducibility | Dual-tag fixed-pixel 2D view alignment tool; `130` pytest tests | Standalone tool |

```text
vla+rl/ · rua/ · wam/ · vla/             # Paradigms (patch + overlay + config.sh, or standalone entry)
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

Built on [`MINT-SJTU/Evo-RLT`](https://github.com/MINT-SJTU/Evo-RLT), [`Open-RUA/uni-robot-agent`](https://github.com/Open-RUA/uni-robot-agent), [`X-Square-Robot/xr-harness`](https://github.com/X-Square-Robot/xr-harness), [`NVlabs/cosmos-policy`](https://github.com/NVlabs/cosmos-policy), [`X-Square-Robot/wall-x`](https://github.com/X-Square-Robot/wall-x), [`yuantianyuan01/FastWAM`](https://github.com/yuantianyuan01/FastWAM), [`Seeed-Projects/reBot-DevArm`](https://github.com/Seeed-Projects/reBot-DevArm), and [`huggingface/lerobot`](https://github.com/huggingface/lerobot). Original code, tools, and docs are licensed under **`Apache-2.0`** ([LICENSE](LICENSE)); upstream patches follow each upstream license (`Apache-2.0` / `MIT`); third-party weights and datasets are not redistributed. See [NOTICE.md](NOTICE.md).
