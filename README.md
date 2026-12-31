<div align="center">

# ReBot B601-RS Embodied AI Stack

<p>
  Real-robot online RL, hybrid embodied agents, world action models, and VLA control<br>
  unified on one calibrated <strong>Seeed ReBot B601-RS</strong> 6-DoF platform.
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
  <a href="#uni-robot-agent">uni-robot-agent</a> ·
  <a href="#evo-rlt">Evo-RLT</a> ·
  <a href="#wam">World Action Models</a> ·
  <a href="#vla">Wall-OSS-0.5</a> ·
  <a href="#benchmark">Benchmark</a> ·
  <a href="#packages">Packages</a> ·
  <a href="docs/architecture.md">Architecture</a>
</p>

</div>

<a id="uni-robot-agent"></a>

## Hybrid Embodied Agent — uni-robot-agent

Three-process isolation on a single **RTX 3090**: decouples the B601 hardware server (`:18830`), a zero-dependency pure-PyTorch `Wall-OSS-0.5` Actor (`:18834`), and the VLM Agent CLI (`:8765`). A minimal upstream patch (**`+35 / -10`** lines across `6` files) adds `deferred_step_observation` for stutter-free `30 Hz` chunks over 3 sequential USB cameras, paired with pure-NumPy FK/DLS-IK/SLERP and **`verified_mode0`** shutdown (`32/32` B601 + `5/5` Actor + `41` Agent tests).

> *"Unscrew the light bulb without letting it drop and place it inside the black rectangular box."* — Direct `clean` closed-loop run (`59.1 s` highlight from `19:26` zero-fault execution, `9` turns, `verified_mode0`).

| Unscrew Bulb & Place Into Box (`59.1 s` highlight from `19:26` run) |
| :---: |
| ![uni-robot-agent unscrew bulb and place into box](assets/rua/rua_unscrew_bulb_to_box.gif) |

[Package](agentic_robot/B601_RS_over_RUA/README.md) · [Quickstart](agentic_robot/B601_RS_over_RUA/QUICKSTART.md) · [3-Process Architecture Report](docs/rua_hybrid_agent.md)

<a id="evo-rlt"></a>

## Real-Robot Online RL — Evo-RLT

Offline-to-online **RL-Token + Chunk Actor-Critic** post-training over dual-CAN human-in-the-loop (HIL) intervention on physical B601-RS hardware:

- **HIL online gains** — **`Cube2Box`** improved **`3/10 → 7/10`** (Exp G2, out-of-band drift reduced `+14.2% → +0.85%`); **`ScrewBulb`** reached **`10/10`** (`r01`, only **`10`** online HIL episodes) from **`8/10`** (`Wall-OSS-0.5` SFT) via chunk-anchor relative arm actions and RTC anchor reprojection.
- **Real-time `30 Hz` loop** — `defer_encoding` online replay (**`1.65 ms`**), lazy inference tokenization (**`55.6 → 1.54 ms`**, `36×` faster), and `arm_startup_warmup` RTC generation isolation.
- **Contact-safe mechanics** — 1:1 CAD dual-view projections and real-robot torque telemetry (`n=1,429` steps) show shallow grasp drift (`+17–24 mm`) amplifies parasitic lateral wrench **`3.0×`** (`1.15 → 3.45 Nm`, peak **`7.86 Nm`**).

| `Cube2Box` HIL (Exp G2 `r02`, `1.5×`) | `ScrewBulb` HIL (`r01`, `3×`) |
| :---: | :---: |
| ![Evo-RLT Cube2Box HIL](assets/evo_rlt/evo_rlt_cube2box_hil.gif) | ![Evo-RLT ScrewBulb HIL](assets/evo_rlt/evo_rlt_screw_bulb_hil.gif) |

**Contact mechanics & parasitic wrench analysis:**

| E27 Shell Deformation (Front CAD) | Open-Side Slip Ejection (Side CAD) | Measured Parasitic Wrench |
| :---: | :---: | :---: |
| ![E27 deformation schematic](assets/evo_rlt/fig0_bulb_damage_schematic_clean.png) | ![Bulb slip schematic](assets/evo_rlt/fig0_bulb_slip_schematic_clean.png) | ![Parasitic wrench telemetry](assets/evo_rlt/fig1_bulb_parasitic_wrench.png) |

<details>
<summary>Exp G1 → G2 online instability post-mortem (sawtooth jitter, spatial collapse & drift)</summary>

- **Sawtooth jitter (`beta=0.02`)**: ruled out human demo jitter; traced to a flat 70-D MLP Critic rewarding high-frequency ReLU noise (`actor_smooth_weight=0.5` removed jitter via constant-offset early lifting and was reverted).
- **Spatial collapse & chained drift**: early positive episodes collapsed to `1/5` of the offline `pan` span, and chained warm-start amplified OOB error to `+14.2%`.
- **Clean recipe**: reverting to `beta=0.3`, `50:50` offline/online mix, clean baseline restart per round, and 6-grid spatial/rotation HIL collection cut OOB drift to **`+0.85%`** and lifted success **`3/10 → 7/10`**.

</details>

[Package](vla+rl/B601_RS_over_Evo-RLT/README.md) · [Quickstart](vla+rl/B601_RS_over_Evo-RLT/QUICKSTART.md) · [Evo-RLT Deep Dive](docs/evo_rlt_deep_dive.md) · [Contact Mechanics](docs/evo_rlt_screw_bulb_mechanics.md)

<a id="wam"></a>

## World Action Models — Cosmos Policy & FastWAM

Two distinct video-world-model action architectures adapted and verified on the same physical 6-DoF arm:

- **`Cosmos Policy` (Pure B601-RS)** — `Cosmos-Predict2-2B` trained on `200` tabletop demos (`85,973` frames, true `t+16` future observations) with `16×7` joint chunks, `5`-step denoising, `8`-step exec @ `30 Hz`, loopback HTTP server/client split, `front_home`, deterministic `Robot Init` perturbation, and **`278`** passing offline client tests.
- **`FastWAM`** — `Wan2.2-TI2V-5B` + `ActionDiT` predicting `7`-D base-frame EE-delta anchored to live measured FK, with Guided RTC, SHA-256 provenance audit, and **`432`** CPU regression tests.

**Cosmos Policy (Pure B601-RS, `3×`):**

| `Grasp the cube to the bowl` | `Grasp the pen to the box` | `Grasp the cube into the closed top drawer` |
| :---: | :---: | :---: |
| ![Cosmos Policy cube to bowl](assets/cosmos_policy/cosmos_cube_to_bowl.gif) | ![Cosmos Policy pen to box](assets/cosmos_policy/cosmos_pen_to_box.gif) | ![Cosmos Policy cube into drawer](assets/cosmos_policy/cosmos_cube_into_drawer.gif) |

<details>
<summary>Cosmos-Predict2-2B world-model future imagination (`t+16`, Robot Init)</summary>

![Cosmos Policy WAM future prediction](assets/cosmos_policy/cosmos_wam_future_drawer.gif)

</details>

**FastWAM (Guided RTC, `1×`):**

| `Grasp the cube to the bowl` | `Grasp the pen to the box` | `Grasp the cube into the closed top drawer` |
| :---: | :---: | :---: |
| [![FastWAM cube](assets/fastwam/fastwam-cube-rtc.gif)](https://juxingyiwan.github.io/fastwam/#cube) | [![FastWAM pen](assets/fastwam/fastwam-pen-rtc.gif)](https://juxingyiwan.github.io/fastwam/#pen) | [![FastWAM drawer](assets/fastwam/fastwam-drawer-rtc.gif)](https://juxingyiwan.github.io/fastwam/#drawer) |

[Cosmos Policy Package](wam/B601_RS_over_Cosmos-Policy/README.md) · [Cosmos Policy Guide](docs/cosmos_policy_b601.md) · [FastWAM Entry](wam/B601_RS_over_FastWAM/README.md) · [FastWAM Repo](https://github.com/juxingyiwan/fastwam)

<a id="vla"></a>

## Real-Time VLA — Wall-OSS-0.5

Flow RTC real-time chunking and 7-DoF B601-RS deployment for long-horizon light-bulb unscrewing under standard lighting and strong sunlight/glare, backed by benchmark validation (**LIBERO `98.2%`**, **RoboTwin 2.0 `78.0% / 86.6%`**).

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

Same **Seeed ReBot B601-RS** platform comparing data efficiency, real-robot success, wall-clock speed, and training compute / inference token overhead across four tracks (no API pricing):

| Paradigm / Method | Data | Success | Episode Time | Training Compute / Inference Overhead | Engineering Trade-off |
| --- | :---: | :---: | :---: | --- | --- |
| **VLA (SFT)**<br>`Wall-OSS-0.5` | `50` demos<br>(`47k` frames) | **`80%`**<br>(`8/10`) | **`~40–47 s`**<br>(`30 Hz` loop) | Train: `3× A800 × 17.1 h` (`~51.4 GPU·h`)<br>Infer: `1× RTX 3090` (`0` API tokens) | Fastest & glare-robust; SFT still shows shallow-grasp drift & parasitic torque risk |
| **VLA + Online RL**<br>`Evo-RLT` | Reuse `50`<br>+ **`10` HIL** | **`100%`**<br>(`10/10`) | **`~48 s`**<br>(`30 Hz` loop) | Post-train: `1× RTX 3090 ~4.4 h`<br>Infer: `1× RTX 3090` (`0` API tokens) | Best high-rate deployment: `10` HIL eps eliminate tail failures with zero token cost |
| **Agentic (RUA)**<br>`uni-robot-agent` | **`0` demos**<br>(Zero-shot) | **`100%`**<br>(`3/3`*) | **`19.2 min`**<br>(`929 s` / `207 s`) | Train: `0`<br>Infer: **`4.93M` tok/run** (cache **`97.7%`**) | Zero-shot composite unscrew + drop-free box place; VLM reasoning takes `81%` of time |
| **Agentic (RUA)**<br>`XR-Harness` | **`0` demos**<br>(Zero-shot) | **`100%`**<br>(`3/3`*) | **`13.5 min`**<br>(`546 s` / `261 s`) | Train: `0`<br>Infer: **`3.21M` tok/run** (cache **`96.2%`**) | At identical `100%`: **`-35%` tokens, `-41%` model time, `-30%` wall time, `-20%` reqs** |

<sub>* Scope: VLA / RLT evaluate <em>"Unscrew the light bulb"</em> (unscrew &amp; place on table, <code>n=10</code>); both Agentic RUA tracks evaluate the extended composite task <em>"Unscrew the light bulb without letting it drop and place it inside the black rectangular box"</em> (<code>n=3</code> each, <code>6/6 = 100%</code>, combined mean <code>16.3 min</code>, <code>4.07M</code> tok/run, <code>97.1%</code> cache hit).</sub>

<details>
<summary>Agentic harness token &amp; latency breakdown (<code>uni-robot-agent</code> vs <code>XR-Harness</code>)</summary>

| Track | Success | Wall Time (Model / Tool) | Reqs / Run | Total Tokens | Uncached / Cached (Hit Rate) | Output Tokens |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `XR-Harness` | `100%` (`3/3`) | `13.5 min` (`546 s` / `261 s`) | `57.7` | `3.21M` | `121.9K` / `3.08M` (`96.2%`) | `7,822` |
| `uni-robot-agent` | `100%` (`3/3`) | `19.2 min` (`929 s` / `207 s`) | `72.0` | `4.93M` | `113.2K` / `4.81M` (`97.7%`) | `5,448` |
| **Combined Mean** | **`100%` (`6/6`)** | **`16.3 min` (`738 s` / `234 s`)** | **`64.8`** | **`4.07M`** | **`117.5K` / `3.95M` (`97.1%`)** | **`6,635`** |

<sub>Compute breakdown: <code>Wall-OSS-0.5</code> SFT ran <code>5,892</code> steps (<code>12</code> epochs) on <code>3× A800</code> (<code>2026-12-16 21:48 → 12-17 14:56</code>); <code>Evo-RLT</code> incremental post-training on <code>1× RTX 3090</code> comprises RL-Token <code>10k</code> (<code>4.17 h</code>), Transition Cache (<code>~8 min</code>), Offline Chunk AC <code>50k</code> (<code>~7.3 min</code>), and HIL Mixed AC <code>10k</code> (<code>~1.5 min</code>).</sub>

</details>

<a id="infrastructure"></a>

## Reproducible Perception & Safety Base

- **Dual-AprilTag camera alignment** ([`tools/apriltag_camera_align/`](tools/apriltag_camera_align/README.md)) — fixed-pixel reference web tool with 2D/3D threshold decoupling, runtime resolution switch, optical-flow fallback, and atomic backups (**`128`** pytest tests).
- **Shared 7-DoF contract** ([`data/README.md`](data/README.md)) — `LeRobot v3.0` (`30 Hz`), `can0 @ 1 Mbps` single-owner lock, forward-swept `front_home`, and seeded 6-axis `Robot Init` perturbations.
- **Physical safety redlines** ([`SECURITY.md`](SECURITY.md)) — offline checks first, explicit `--allow-motion --operator-authorized` gate, dual-layer thermal protection (`65/70°C` HIL vs `115/125/135°C` native RobStride `t_mos`), and **`verified_mode0`** disable verification.

<a id="packages"></a>

## Packages & Repository Layout

| Package | Paradigm | Key Verified Result | Delivery |
| --- | --- | --- | --- |
| [`vla+rl/B601_RS_over_Evo-RLT`](vla+rl/B601_RS_over_Evo-RLT/README.md) | Real-Robot Online RL | `Cube2Box` `3/10 → 7/10`; `ScrewBulb` `8/10 → 10/10` (`10` HIL eps) | Full (`patch + overlay`) |
| [`agentic_robot/B601_RS_over_RUA`](agentic_robot/B601_RS_over_RUA/README.md) | Hybrid Embodied Agent | Direct `clean` 2 full runs (`verified_mode0`); `32/32` + `5/5` tests | Full (`patch + overlay`) |
| [`wam/B601_RS_over_Cosmos-Policy`](wam/B601_RS_over_Cosmos-Policy/README.md) | World Action Model (Pure B601) | 3 tasks (`200` demos / `85,973` frames); `278` offline tests | Full (`patch + overlay`) |
| [`wam/B601_RS_over_FastWAM`](wam/B601_RS_over_FastWAM/README.md) | World Action Model | 3 real-robot RTC demos; `432` CPU regression tests | [Standalone Repo](https://github.com/juxingyiwan/fastwam) |
| [`vla/B601_RS_over_Wall-OSS-0.5`](vla/B601_RS_over_Wall-OSS-0.5/README.md) | VLA Fine-Tuning & RTC | Bulb unscrewing (standard & glare); LIBERO `98.2%` | [Standalone Repo](https://github.com/juxingyiwan/wall-x) |
| [`tools/apriltag_camera_align`](tools/apriltag_camera_align/README.md) | Perception Reproducibility | Dual-tag fixed-pixel web tool; `128` pytest tests | Standalone tool |

```text
vla+rl/ · agentic_robot/ · wam/ · vla/   # Paradigms (patch + overlay + config.sh, or standalone entry)
tools/apriltag_camera_align/             # Dual-AprilTag fixed-pixel camera alignment web app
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

Built on [`MINT-SJTU/Evo-RLT`](https://github.com/MINT-SJTU/Evo-RLT), [`Open-RUA/uni-robot-agent`](https://github.com/Open-RUA/uni-robot-agent), [`NVlabs/cosmos-policy`](https://github.com/NVlabs/cosmos-policy), [`X-Square-Robot/wall-x`](https://github.com/X-Square-Robot/wall-x), [`yuantianyuan01/FastWAM`](https://github.com/yuantianyuan01/FastWAM), [`Seeed-Projects/reBot-DevArm`](https://github.com/Seeed-Projects/reBot-DevArm), and [`huggingface/lerobot`](https://github.com/huggingface/lerobot). Original code, tools, and docs are licensed under **`Apache-2.0`** ([LICENSE](LICENSE)); upstream patches follow each upstream license (`Apache-2.0` / `MIT`); third-party weights and datasets are not redistributed. See [NOTICE.md](NOTICE.md).
