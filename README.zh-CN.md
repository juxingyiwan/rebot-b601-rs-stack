<div align="center">

# ReBot B601-RS 具身智能全栈工程与前沿范式实践

<p>
  围绕同一台已标定的 <strong>Seeed ReBot B601-RS</strong> 6-DoF 机械臂，<br>
  统一落地真机在线强化学习、混合具身智能体、世界动作模型与实时 VLA 控制。
</p>

<p>
  <a href="https://github.com/juxingyiwan/rebot-b601-rs-stack/actions/workflows/ci.yml"><img src="https://github.com/juxingyiwan/rebot-b601-rs-stack/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-3B82F6?style=flat" alt="License"></a>
  <a href="https://github.com/Seeed-Projects/reBot-DevArm"><img src="https://img.shields.io/badge/Robot-Seeed%20B601--RS-10B981?style=flat" alt="Robot"></a>
  <a href="REPO_SPEC.md"><img src="https://img.shields.io/badge/Spec-Patch%20%2B%20Overlay-6366F1?style=flat" alt="Spec"></a>
  <a href="data/README.md"><img src="https://img.shields.io/badge/Data-LeRobot%20v3.0-F59E0B?style=flat" alt="Data"></a>
</p>

<p>
  <a href="README.md"><strong>English</strong></a> ·
  <a href="#uni-robot-agent">uni-robot-agent</a> ·
  <a href="#evo-rlt">Evo-RLT</a> ·
  <a href="#wam">世界动作模型</a> ·
  <a href="#vla">Wall-OSS-0.5</a> ·
  <a href="#packages">子包总览</a> ·
  <a href="docs/architecture.md">系统架构</a>
</p>

</div>

<a id="uni-robot-agent"></a>

## 混合具身智能体 — uni-robot-agent

单张 **RTX 3090** 三进程隔离：解耦 B601 硬件服务（`:18830`）、零依赖纯 PyTorch `Wall-OSS-0.5` Actor（`:18834`）与 VLM Agent CLI（`:8765`）。上游仅做极简补丁（`6` 个文件、**`+35 / -10`** 行）引入 `deferred_step_observation`，消除 3 路串行相机在 `30 Hz` 动作块中的重开顿挫，配套纯 NumPy FK/DLS-IK/SLERP 与 **`verified_mode0`** 原子停机（`32/32` B601 + `5/5` Actor + `41` Agent 单测通过）。

> 指令：*"Unscrew the light bulb without letting it drop and place it inside the black rectangular box."* — Direct `clean` 闭环实机演示（剪辑自 `23:26` 与 `18:50` 两次零故障完整运行）。

| 标准室内光（`60.2 s` 剪辑版） | 日光 / 强阴影扰动（`57.8 s` 剪辑版） |
| :---: | :---: |
| ![uni-robot-agent 室内光拧灯泡入盒](assets/rua/rua_unscrew_bulb_to_box_indoor.gif) | ![uni-robot-agent 日光阴影拧灯泡入盒](assets/rua/rua_unscrew_bulb_to_box_daylight.gif) |

[复现包](agentic_robot/B601_RS_over_RUA/README.md) · [快速上手](agentic_robot/B601_RS_over_RUA/QUICKSTART.md) · [三进程架构报告](docs/rua_hybrid_agent.md)

<a id="evo-rlt"></a>

## 真机在线强化学习 — Evo-RLT

面向 B601-RS 双 CAN 人机协同介入（HIL）的离线转在线 **RL-Token + Chunk Actor-Critic** 后训练闭环：

- **真机在线收益** — **`Cube2Box`** 由 **`3/10 → 7/10`**（Exp G2，带外漂移由 `+14.2%` 降至 **`+0.85%`**）；**`ScrewBulb`** 基于块锚相对动作与 RTC 跨锚点重投影，仅用 **`10`** 条在线 HIL 数据即由 **`8/10`**（`Wall-OSS-0.5` SFT）提升至 **`10/10`**（`r01`）。
- **`30 Hz` 实时系统** — `defer_encoding` 在线回放（**`1.65 ms`**）、推理懒分词（**`55.6 → 1.54 ms`**，`36×` 加速）与 `arm_startup_warmup` RTC 代际隔离。
- **接触安全力学** — 1:1 CAD 双视角投影与真机力矩遥测（`n=1,429` 步）证实浅抓上漂（`+17–24 mm`）将侧向寄生弯矩放大 **`3.0×`**（`1.15 → 3.45 Nm`，峰 **`7.86 Nm`**）。

| `Cube2Box` HIL（Exp G2 `r02`，`1.5×`） | `ScrewBulb` HIL（`r01`，`3×`） |
| :---: | :---: |
| ![Evo-RLT Cube2Box HIL](assets/evo_rlt/evo_rlt_cube2box_hil.gif) | ![Evo-RLT ScrewBulb HIL](assets/evo_rlt/evo_rlt_screw_bulb_hil.gif) |

**接触力学与寄生弯矩机理：**

| E27 螺口形变（正视图 CAD） | 光滑圆体侧面滑脱（侧视图 CAD） | 寄生侧向弯矩实测遥测 |
| :---: | :---: | :---: |
| ![E27 螺口形变原理](assets/evo_rlt/fig0_bulb_damage_schematic_clean.png) | ![灯泡侧面滑脱原理](assets/evo_rlt/fig0_bulb_slip_schematic_clean.png) | ![寄生弯矩实测](assets/evo_rlt/fig1_bulb_parasitic_wrench.png) |

<details>
<summary>Exp G1 → G2 在线失稳根因复盘（锯齿抖动、空间坍缩与链式漂移）</summary>

- **锯齿抖动（`beta=0.02`）**：排除人工示教抖动，定位到 70 维扁平 MLP Critic 奖励高频 ReLU 扰动；`actor_smooth_weight=0.5` 虽去抖但诱发整块上抬抓空，已回退。
- **空间坍缩与链式漂移**：早期正样本仅覆盖离线 `pan` 跨度的 `1/5`，链式续训将带外误差放大至 `+14.2%`。
- **稳定配方**：回归 `beta=0.3`、`50:50` 混采、每轮从干净离线基线重启，配合 6 宫格空间×旋转 HIL 采集，将带外漂移压至 **`+0.85%`**，成功率由 **`3/10 → 7/10`**。

</details>

[复现包](vla+rl/B601_RS_over_Evo-RLT/README.md) · [快速上手](vla+rl/B601_RS_over_Evo-RLT/QUICKSTART.md) · [Evo-RLT 深度剖析](docs/evo_rlt_deep_dive.md) · [接触力学机理](docs/evo_rlt_screw_bulb_mechanics.md)

<a id="wam"></a>

## 世界动作模型 — Cosmos Policy 与 FastWAM

在同一台 6-DoF 物理机械臂上并行适配并验证两条视频世界动作模型路线：

- **`Cosmos Policy`（纯 B601 真机适配）** — 基于 `Cosmos-Predict2-2B` 在 `200` 集桌面真机数据（`85,973` 帧、真实 `t+16` 未来观测）上微调，`16×7` 关节块、`5` 步去噪、`8` 步执行 @ `30 Hz`，HTTP 服务客户端解耦、`front_home`、确定性 `Robot Init` 扰动与 **`278`** 项离线单测通过。
- **`FastWAM`** — `Wan2.2-TI2V-5B` + `ActionDiT` 预测 `7` 维基座系 EE-Delta 并实时锚定实测 FK，配套 Guided RTC、SHA-256 源码溯源审计与 **`432`** 项 CPU 回归测试。

**Cosmos Policy（纯 B601-RS 真机，`3×`）：**

| `Grasp the cube to the bowl` | `Grasp the pen to the box` | `Grasp the cube into the closed top drawer` |
| :---: | :---: | :---: |
| ![Cosmos Policy cube to bowl](assets/cosmos_policy/cosmos_cube_to_bowl.gif) | ![Cosmos Policy pen to box](assets/cosmos_policy/cosmos_pen_to_box.gif) | ![Cosmos Policy cube into drawer](assets/cosmos_policy/cosmos_cube_into_drawer.gif) |

<details>
<summary>Cosmos-Predict2-2B 世界模型未来帧想象（`t+16`，Robot Init）</summary>

![Cosmos Policy WAM 未来预测](assets/cosmos_policy/cosmos_wam_future_drawer.gif)

</details>

**FastWAM（Guided RTC，`1×`）：**

| `Grasp the cube to the bowl` | `Grasp the pen to the box` | `Grasp the cube into the closed top drawer` |
| :---: | :---: | :---: |
| [![FastWAM cube](assets/fastwam/fastwam-cube-rtc.gif)](https://juxingyiwan.github.io/fastwam/#cube) | [![FastWAM pen](assets/fastwam/fastwam-pen-rtc.gif)](https://juxingyiwan.github.io/fastwam/#pen) | [![FastWAM drawer](assets/fastwam/fastwam-drawer-rtc.gif)](https://juxingyiwan.github.io/fastwam/#drawer) |

[Cosmos Policy 复现包](wam/B601_RS_over_Cosmos-Policy/README.md) · [Cosmos Policy 文档](docs/cosmos_policy_b601.md) · [FastWAM 入口](wam/B601_RS_over_FastWAM/README.md) · [FastWAM 独立仓](https://github.com/juxingyiwan/fastwam)

<a id="vla"></a>

## 实时 VLA 控制 — Wall-OSS-0.5

面向长程拧灯泡任务的 Flow RTC 实时动作块与 B601-RS 7 自由度适配，覆盖标准室内光与强阳光反光扰动，并在标准仿真基准完成验证（**LIBERO `98.2%`**、**RoboTwin 2.0 `78.0% / 86.6%`**）。

| 拧灯泡（标准室内光） | 拧灯泡（强阳光 / 阴影 / 反光扰动） |
| :---: | :---: |
| [![Unscrew bulb standard](assets/wall_x/rebot_unscrew_the_light_bulb.gif)](https://juxingyiwan.github.io/wall-x/showcase.html#bulb) | [![Unscrew bulb lighting](assets/wall_x/rebot_unscrew_the_light_bulb_lighting.gif)](https://juxingyiwan.github.io/wall-x/showcase.html#bulb-lighting) |

<details>
<summary>Flow RTC 开关对比与 LIBERO 训练 Loss 曲线</summary>

| Flow RTC（左：开启，右：关闭） | LIBERO 训练 Flow Loss |
| :---: | :---: |
| [![Flow RTC](assets/wall_x/rebot_walloss05_rtc_comparison.gif)](https://juxingyiwan.github.io/wall-x/#rtc) | ![LIBERO 训练 loss 对比](assets/wall_x/libero_training_loss.png) |

</details>

[Wall-OSS-0.5 入口](vla/B601_RS_over_Wall-OSS-0.5/README.md) · [Wall-X 独立仓](https://github.com/juxingyiwan/wall-x)

<a id="infrastructure"></a>

## 可复现感知与硬件安全基座

- **双 AprilTag 相机对齐**（[`tools/apriltag_camera_align/`](tools/apriltag_camera_align/README.md)）— 固定像素参考对齐 Web 工具，支持 2D/3D 阈值解耦、运行时分辨率切换、光流兜底与原子备份（**`128`** 项 pytest 测试）。
- **统一 7-DoF 契约**（[`data/README.md`](data/README.md)）— `LeRobot v3.0`（`30 Hz`）、`can0 @ 1 Mbps` 单进程锁、前探归位 `front_home` 与固定随机种子的 6 轴 `Robot Init` 扰动。
- **真机安全红线**（[`SECURITY.md`](SECURITY.md)）— 先离线验证后实机、显式 `--allow-motion --operator-authorized` 授权门禁、双层热保护（HIL `65/70°C` vs 原生 RobStride `t_mos` `115/125/135°C`）与 **`verified_mode0`** 失能核验。

<a id="packages"></a>

## 子包总览与目录结构

| 子包 | 范式 | 核心已验证结果 | 交付形态 |
| --- | --- | --- | --- |
| [`vla+rl/B601_RS_over_Evo-RLT`](vla+rl/B601_RS_over_Evo-RLT/README.md) | 真机在线 RL | `Cube2Box` `3/10 → 7/10`；`ScrewBulb` `8/10 → 10/10`（`10` 条 HIL） | 完整包（`patch + overlay`） |
| [`agentic_robot/B601_RS_over_RUA`](agentic_robot/B601_RS_over_RUA/README.md) | 混合具身智能体 | Direct `clean` 2 次零故障闭环（`verified_mode0`）；`32/32` + `5/5` 单测 | 完整包（`patch + overlay`） |
| [`wam/B601_RS_over_Cosmos-Policy`](wam/B601_RS_over_Cosmos-Policy/README.md) | 世界动作模型（纯 B601） | 3 任务（`200` 集 / `85,973` 帧）；`278` 项离线单测 | 完整包（`patch + overlay`） |
| [`wam/B601_RS_over_FastWAM`](wam/B601_RS_over_FastWAM/README.md) | 世界动作模型 | 3 项真机 RTC 演示；`432` 项 CPU 回归测试 | [独立主仓](https://github.com/juxingyiwan/fastwam) |
| [`vla/B601_RS_over_Wall-OSS-0.5`](vla/B601_RS_over_Wall-OSS-0.5/README.md) | VLA 微调与 RTC | 标准与强光拧灯泡；LIBERO `98.2%` | [独立主仓](https://github.com/juxingyiwan/wall-x) |
| [`tools/apriltag_camera_align`](tools/apriltag_camera_align/README.md) | 感知可复现基建 | 双码固定像素 Web 对齐工具；`128` 项 pytest 测试 | 独立工具 |

```text
vla+rl/ · agentic_robot/ · wam/ · vla/   # 四大范式子包（patch + overlay + config.sh 或独立入口）
tools/apriltag_camera_align/             # 双 AprilTag 固定像素相机对齐 Web 工具
data/README.md · docs/                   # B601-RS 共享契约、系统架构与技术深度报告
assets/ · scripts/audit_repo.py          # 精选演示素材与自动化规范 / 脱敏 / 断链门禁
REPO_SPEC.md · SECURITY.md · NOTICE.md   # 仓库规范、真机安全红线与三层协议声明
```

贡献代码前请在根目录运行自动化检查（详见 [CONTRIBUTING.md](CONTRIBUTING.md)）：

```bash
python scripts/audit_repo.py
```

## 引用与协议说明

```bibtex
@software{rebot_b601_rs_stack_2026,
  author = {juxingyiwan},
  title  = {ReBot B601-RS Embodied AI Stack},
  year   = {2026},
  url    = {https://github.com/juxingyiwan/rebot-b601-rs-stack}
}
```

基于 [`MINT-SJTU/Evo-RLT`](https://github.com/MINT-SJTU/Evo-RLT)、[`Open-RUA/uni-robot-agent`](https://github.com/Open-RUA/uni-robot-agent)、[`NVlabs/cosmos-policy`](https://github.com/NVlabs/cosmos-policy)、[`X-Square-Robot/wall-x`](https://github.com/X-Square-Robot/wall-x)、[`yuantianyuan01/FastWAM`](https://github.com/yuantianyuan01/FastWAM)、[`Seeed-Projects/reBot-DevArm`](https://github.com/Seeed-Projects/reBot-DevArm) 与 [`huggingface/lerobot`](https://github.com/huggingface/lerobot) 构建。原创代码、工具与文档采用 **`Apache-2.0`**（[LICENSE](LICENSE)）；上游补丁遵循各上游原协议（`Apache-2.0` / `MIT`）；第三方权重与数据集不在本仓分发，详见 [NOTICE.md](NOTICE.md)。
