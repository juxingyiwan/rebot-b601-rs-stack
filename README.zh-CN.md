<div align="center">

# ReBot B601-RS 具身智能工程栈

<p>
  围绕同一台编码器回零（encoder-zeroed）的 <strong>Seeed ReBot B601-RS</strong>（6 自由度机械臂 + 1 自由度夹爪，7 维动作），<br>
  统一实现迭代式人机协同强化学习（HIL-RL）、具身操作智能体（Robot-Use Agent, RUA）、世界动作模型（WAM）与实时 VLA（视觉-语言-动作）控制。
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
  <a href="#agents">RUA</a> ·
  <a href="#evo-rlt">Evo-RLT</a> ·
  <a href="#wam">世界动作模型</a> ·
  <a href="#vla">Wall-OSS-0.5</a> ·
  <a href="#benchmark">跨范式对比</a> ·
  <a href="#packages">子包总览</a> ·
  <a href="docs/architecture.md">系统架构</a>
</p>

</div>

<a id="uni-robot-agent"></a>
<a id="agents"></a>

## RUA — uni-robot-agent 与 XR-Harness

在同一台编码器回零的 **Seeed ReBot B601-RS** 上对比两条零示教 **RUA** 路线，二者采用**同一前沿 VLM 基座与推理配置**（型号脱敏）；其中 **`XR-Harness`** 额外调用本地 **`SAM3`** 视觉分割服务（复合拧灯泡入盒任务均达 **`3/3 (pilot)`**）：

- **`uni-robot-agent`** — 单张 **RTX 3090** 三进程隔离（B601 环境服务、零依赖纯 PyTorch `Wall-OSS-0.5` Actor 服务、Agent CLI），极简上游补丁 **`+35 / -10`** 行引入 `deferred_step_observation`，配套 **`verified_mode0`** 原子停机。Direct `clean` 模式 **`3/3 (pilot)`**（`0` 条示教）；`clean_hybrid + Wall-OSS-0.5` 完成 **`15.3 s`** 实机联调烟雾验证（端到端混合任务评测待补）。
- **`XR-Harness`** — 单进程解耦 **RAP v3（Robot Action Protocol）gRPC** 适配，上游 **`0`** 文件落盘修改（`4156958d`），通过 `MetaPathFinder` 运行时补丁（`xr_b601_platform_patch.py`）对齐原子多相机快照并默认 `--probe` 只读启动。Direct `clean` 模式 **`3/3 (pilot)`**（较前者 **`-35%` Token、`-41%` 思考耗时、`-30%` 总耗时**）。

> 指令：*"Unscrew the light bulb without letting it drop and place it inside the black rectangular box."* — Direct `clean` 零故障闭环实机演示（`pilot`，各 `n=3`）。

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <strong><code>uni-robot-agent</code></strong> · <code>全程 19:26（59.1 s 加速剪辑）</code><br><br>
      <img src="assets/rua/rua_unscrew_bulb_to_box.gif" width="100%" alt="uni-robot-agent 拧灯泡防掉落入盒">
    </td>
    <td width="50%" align="center">
      <strong><code>XR-Harness</code></strong> · <code>全程 11:29（41.0 s 加速剪辑）</code><br><br>
      <img src="assets/xr_harness/xr_harness_unscrew_bulb_to_box.gif" width="100%" alt="XR-Harness 拧灯泡防掉落入盒">
    </td>
  </tr>
</table>

[uni-robot-agent 复现包](rua/B601_RS_over_uni-robot-agent/README.md) · [uni-robot-agent 架构报告](docs/rua_hybrid_agent.md) · [XR-Harness 复现包](rua/B601_RS_over_XR-Harness/README.md) · [XR-Harness 架构报告](docs/xr_harness_b601.md)

<a id="evo-rlt"></a>

## 迭代式离线转在线 HIL-RL — Evo-RLT

面向 B601-RS 双 CAN 人机协同介入（HIL）的 **RL-Token + Chunk Actor-Critic** 后训练闭环：**先采集 HIL 纠偏数据**（`model_updates_during_recording=False`），**离线迭代重训后执行 `0%`-HIL 纯自主评测**：

- **HIL 重训后的自主评测收益** — **`Cube2Box`**（`"Grasp the cube to the bowl"`）由 **`3/10 → 7/10`**（`n=10`，Exp G2，带外漂移由 `+14.2%` 降至 **`+0.85%`**）；**`ScrewBulb`** 经 `10` 条 HIL 纠偏数据离线迭代重训后，**`0%`-HIL 自主评测**达 **`10/10`**（`r01`，`n=10` 试点，无 HIL-DAgger 对照；`Wall-OSS-0.5` SFT 基线 **`8/10`**）。
- **控制循环与推理节拍** — `defer_encoding` 在线回放（**`1.65 ms`**）、推理无条件懒分词（**`55.6 → 1.54 ms`**，`36×` 加速）与 `arm_startup_warmup` RTC（Real-Time Chunking）代际隔离（`Cube2Box` 开启 `rtc=true`；**`ScrewBulb`** 块内下发节拍 **`30 Hz`**、**`rtc=false`**，因单次同步前向 `~560 ms > 333 ms` 10 步块，有效闭环率约 **`~11.4 Hz`**）。
- **接触安全力学动机** — 1:1 CAD 双视角投影与 **单条 `94.5 s` 评测 rollout**（深抓 `n=90` / 浅抓 `n=249`；`n=1,429` 为 `50` 条示教簇）表明，浅抓上漂将未重力补偿的电机电流估算侧向关节力矩代理量放大 **`3.0×`**（`1.15 → 3.45 Nm`，峰 **`7.86 Nm`**）。

| `Cube2Box` HIL 采集轮（Exp G2 `r02`，`1.5×`） | `ScrewBulb` HIL 采集轮（`r01`，`3×`） |
| :---: | :---: |
| ![Evo-RLT Cube2Box HIL](assets/evo_rlt/evo_rlt_cube2box_hil.gif) | ![Evo-RLT ScrewBulb HIL](assets/evo_rlt/evo_rlt_screw_bulb_hil.gif) |

**接触力学与侧向力矩代理量分析：**

| E27 螺口形变（正视图 CAD） | 光滑圆体侧面滑脱（侧视图 CAD） | 侧向关节力矩代理量遥测 |
| :---: | :---: | :---: |
| ![E27 螺口形变原理](assets/evo_rlt/fig0_bulb_damage_schematic_clean.png) | ![灯泡侧面滑脱原理](assets/evo_rlt/fig0_bulb_slip_schematic_clean.png) | ![侧向关节力矩代理量遥测](assets/evo_rlt/fig1_bulb_parasitic_wrench.png) |

<details>
<summary>Exp G1 → G2 迭代失稳根因复盘（锯齿抖动、空间坍缩与链式漂移）</summary>

- **锯齿抖动（`beta=0.02`）**：排除人工示教抖动，定位到 70 维扁平 MLP Critic 奖励高频 ReLU 扰动；`actor_smooth_weight=0.5` 虽去抖但诱发整块上抬抓空，已回退。
- **空间坍缩与链式漂移**：早期正样本仅覆盖离线 `pan` 跨度的 `1/5`，链式续训将带外误差放大至 `+14.2%`。
- **稳定配方**：回归 `beta=0.3`、`50:50` 混采、每轮从干净离线基线重启，配合 6 宫格空间×旋转 HIL 采集，将带外漂移压至 **`+0.85%`**，`0%`-HIL 自主评测由 **`3/10 → 7/10`**。

</details>

[复现包](vla+rl/B601_RS_over_Evo-RLT/README.md) · [快速上手](vla+rl/B601_RS_over_Evo-RLT/QUICKSTART.md) · [Evo-RLT 深度剖析](docs/evo_rlt_deep_dive.md) · [接触力学机理](docs/evo_rlt_screw_bulb_mechanics.md)

<a id="wam"></a>

## 世界动作模型（WAM） — Cosmos Policy 与 FastWAM

在同一台编码器回零的 **6 自由度机械臂 + 1 自由度夹爪**上完成两条视频世界动作模型路线的**真机部署定性验证**（无测试时搜索/MPC 的直接策略推理；系统性 `k/N` 成功率与分块延迟评测待补）：

- **`Cosmos Policy`（基础直出策略）** — 基于 `Cosmos-Predict2-2B` 在 `200` 集桌面真机数据（`85,973` 帧、真实 `t+16` 未来观测）上微调，`16×7` 关节块、`5` 步去噪、`8` 步执行（`serial` HTTP 推理在块间存在停顿，块内目标 `30 Hz`），服务客户端解耦、`front_home` 与确定性 `Robot Init` 扰动。
- **`FastWAM`** — `Wan2.2-TI2V-5B` + `ActionDiT` 预测 `7` 维基座系 EE-Delta 并实时锚定实测 FK，配套 Guided RTC、SHA-256 源码溯源审计与 **`432`** 项 CPU 回归测试。

**Cosmos Policy（基础直出策略，`3×`）：**

| `Grasp the cube to the bowl` | `Grasp the pen to the box` | `Grasp the cube into the closed top drawer` |
| :---: | :---: | :---: |
| ![Cosmos Policy cube to bowl](assets/cosmos_policy/cosmos_cube_to_bowl.gif) | ![Cosmos Policy pen to box](assets/cosmos_policy/cosmos_pen_to_box.gif) | ![Cosmos Policy cube into drawer](assets/cosmos_policy/cosmos_cube_into_drawer.gif) |

<details>
<summary>Cosmos-Predict2-2B 未来帧诊断可视化（`t+16`，不改变执行动作）</summary>

![Cosmos Policy WAM 未来预测](assets/cosmos_policy/cosmos_wam_future_drawer.gif)

</details>

**FastWAM（Guided RTC，`1×`）：**

| `Grasp the cube to the bowl` | `Grasp the pen to the box` | `Grasp the cube into the closed top drawer` |
| :---: | :---: | :---: |
| [![FastWAM cube](assets/fastwam/fastwam-cube-rtc.gif)](https://juxingyiwan.github.io/fastwam/#cube) | [![FastWAM pen](assets/fastwam/fastwam-pen-rtc.gif)](https://juxingyiwan.github.io/fastwam/#pen) | [![FastWAM drawer](assets/fastwam/fastwam-drawer-rtc.gif)](https://juxingyiwan.github.io/fastwam/#drawer) |

[Cosmos Policy 复现包](wam/B601_RS_over_Cosmos-Policy/README.md) · [Cosmos Policy 文档](docs/cosmos_policy_b601.md) · [FastWAM 入口](wam/B601_RS_over_FastWAM/README.md) · [FastWAM 独立仓](https://github.com/juxingyiwan/fastwam)

<a id="vla"></a>

## 实时 VLA 控制 — Wall-OSS-0.5

面向长程拧灯泡任务的 Flow RTC 实时动作块与 **6 自由度机械臂 + 1 自由度夹爪（7 维动作）** 适配，覆盖标准室内光与强阳光反光扰动，并在标准仿真基准完成验证（**LIBERO `98.2%`**、**RoboTwin 2.0（5 任务子集：Clean `78.0%` / Rand `86.6%`）**）。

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

<a id="benchmark"></a>

## 跨范式对比 — 拧灯泡真机基准

在同一台编码器回零的 **Seeed ReBot B601-RS** 平台上横向对比四条技术路线的任务口径、数据门槛、真机结果、单次耗时与算力 / Token 开销（不依赖 API 标价）：

| 范式 / 方案 | 任务口径 | 数据门槛 | 真机结果 | 单次耗时（思考 / 执行） | 训练算力 / 推理开销 | 核心权衡与定位 |
| --- | --- | :---: | :---: | :---: | --- | --- |
| **VLA (SFT)**<br>`Wall-OSS-0.5` | 拧下放桌面（`n=10`） | `50` 条遥操<br>(`47k` 帧) | **`80%`**<br>(`8/10`) | **`~40–47 s`**<br>(`30 Hz` 连续闭环) | 训练：`3× A800 × 17.1 h` (`~51.4 GPU·h`)<br>推理：本地单卡 `3090`（`0` API） | 执行最快、抗强光；纯 SFT 存在浅抓上漂与侧向力矩代理上升 |
| **VLA + 迭代式 HIL-RL**<br>`Evo-RLT` | 拧下放桌面（`n=10`，试点） | 复用 `50` 条<br>+ **`10` 条 HIL** | **`100%`**<br>(`10/10`，`0%`-HIL*) | **`~48 s`**<br>（块内 `30 Hz` / 闭环 `~11.4 Hz`，`rtc=false`） | 增量训练：单卡 `3090 ~4.4 h`<br>推理：本地单卡 `3090`（`0` API） | 本地零 Token 闭环；`n=10` 试点无 HIL-DAgger 对照及后测力矩遥测 |
| **RUA**<br>`uni-robot-agent`（Direct 模式） | 拧下防掉落入黑盒（`n=3`） | **`0` 条示教**<br>（Direct `clean`） | **`3/3 (pilot)`** | **`19.2 min`**<br>(`929 s` / `207 s`) | 训练：`0`<br>推理：**`4.93M` tok/次**（缓存 **`97.7%`**） | 零示教复合长链路；瓶颈在 VLM 思考（占 `81%`） |
| **RUA**<br>`XR-Harness`（Direct + SAM3） | 拧下防掉落入黑盒（`n=3`） | **`0` 条示教**<br>（Direct `clean`） | **`3/3 (pilot)`** | **`13.5 min`**<br>(`546 s` / `261 s`) | 训练：`0`<br>推理：**`3.21M` tok/次**（缓存 **`96.2%`**） | 同基座 + 本地 `SAM3`：**Token `-35%`、思考 `-41%`、总耗时 `-30%`、请求 `-20%`** |

<sub>* <code>Evo-RLT</code> 成绩为基于 HIL 纠偏数据离线迭代重训后的 <strong><code>0%</code>-HIL 纯自主评测</strong>（<code>model_updates_during_recording=False</code>，Stage 4 为纯离线 Chunk AC）。两条 RUA 路线使用<strong>同一前沿 VLM 基座与推理配置</strong>（型号脱敏）；<code>XR-Harness</code> 额外调用本地 <code>SAM3</code> 视觉分割服务。<code>uni-robot-agent</code> 的 <code>19.2 min</code> 为 12 月 31 日同批 3 次运行均值（<code>16.00 / 20.85 / 20.70 min</code>）。</sub>

<a id="infrastructure"></a>

## 可复现感知与硬件安全基座

- **双 AprilTag 固定像素 2D 视角对齐**（[`tools/apriltag_camera_align/`](tools/apriltag_camera_align/README.md)）— 固定像素参考 Web 工具（默认模式无内参 / 无 3D SE(3) / 无手眼外参），支持 2D/3D 阈值解耦、运行时分辨率切换、光流兜底与原子备份（**`130`** 项 pytest 测试）。
- **统一 6 臂 + 1 夹爪契约**（[`data/README.md`](data/README.md)）— `LeRobot v3.0`（`30 Hz`）、`q_phys = q_lerobot_cmd * [1,1,-1,-1,-1,1,6]`、统一 CAN 独占锁（`B601_CAN_LOCK_PATH`）、前探归位 `front_home` 与固定随机种子的 6 轴 `Robot Init` 扰动。
- **真机安全红线**（[`SECURITY.md`](SECURITY.md)）— 先离线验证后实机、显式 `--allow-motion --operator-authorized` / `--execute --operator-authorized` 授权门禁、`front_home` 与夹爪归零堵转 fail-closed、**按负载分档热包络**（Cosmos `65°C`、Evo-RLT `65/70°C`、`uni-robot-agent` / `XR-Harness` `115/125/135°C`）与 **`verified_mode0`** 失能核验。

<a id="packages"></a>

## 子包总览与目录结构

| 子包 | 范式 | 核心已验证结果 | 交付形态 |
| --- | --- | --- | --- |
| [`vla+rl/B601_RS_over_Evo-RLT`](vla+rl/B601_RS_over_Evo-RLT/README.md) | 迭代式 HIL-RL | `Cube2Box` `3/10 → 7/10`；`ScrewBulb` `8/10 → 10/10`（`0%`-HIL，`n=10` 试点） | 完整包（`patch + overlay`） |
| [`rua/B601_RS_over_uni-robot-agent`](rua/B601_RS_over_uni-robot-agent/README.md) | RUA | `uni-robot-agent`：Direct `clean` `3/3 (pilot)`；`clean_hybrid` `15.3 s` 烟雾联调（`verified_mode0`） | 完整包（`patch + overlay`） |
| [`rua/B601_RS_over_XR-Harness`](rua/B601_RS_over_XR-Harness/README.md) | RUA · RAP v3 | `XR-Harness`：Direct `clean` `3/3 (pilot)`（`-35%` tok / `-41%` 思考耗时）；`17` 项单测 | 完整包（`overlay + runtime patch`） |
| [`wam/B601_RS_over_Cosmos-Policy`](wam/B601_RS_over_Cosmos-Policy/README.md) | WAM（基础直出策略） | 3 任务真机定性演示（`200` 集 / `85,973` 帧）；`283` 项通过（`49` 组） | 完整包（`patch + overlay`） |
| [`wam/B601_RS_over_FastWAM`](wam/B601_RS_over_FastWAM/README.md) | 世界动作模型 | 3 项真机 RTC 定性演示；`432` 项 CPU 回归测试 | [独立主仓](https://github.com/juxingyiwan/fastwam) |
| [`vla/B601_RS_over_Wall-OSS-0.5`](vla/B601_RS_over_Wall-OSS-0.5/README.md) | VLA 微调与 RTC | 标准与强光拧灯泡；LIBERO `98.2%` / RoboTwin `5` 任务子集 | [独立主仓](https://github.com/juxingyiwan/wall-x) |
| [`tools/apriltag_camera_align`](tools/apriltag_camera_align/README.md) | 感知可复现基建 | 双码固定像素 2D 视角对齐 Web 工具；`130` 项 pytest 测试 | 独立工具 |

```text
vla+rl/ · rua/ · wam/ · vla/             # 四大范式子包（patch + overlay + config.sh 或独立入口）
tools/apriltag_camera_align/             # 双 AprilTag 固定像素 2D 视角对齐 Web 工具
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

基于 [`MINT-SJTU/Evo-RLT`](https://github.com/MINT-SJTU/Evo-RLT)、[`Open-RUA/uni-robot-agent`](https://github.com/Open-RUA/uni-robot-agent)、[`X-Square-Robot/xr-harness`](https://github.com/X-Square-Robot/xr-harness)、[`NVlabs/cosmos-policy`](https://github.com/NVlabs/cosmos-policy)、[`X-Square-Robot/wall-x`](https://github.com/X-Square-Robot/wall-x)、[`yuantianyuan01/FastWAM`](https://github.com/yuantianyuan01/FastWAM)、[`Seeed-Projects/reBot-DevArm`](https://github.com/Seeed-Projects/reBot-DevArm) 与 [`huggingface/lerobot`](https://github.com/huggingface/lerobot) 构建。原创代码、工具与文档采用 **`Apache-2.0`**（[LICENSE](LICENSE)）；上游补丁遵循各上游原协议（`Apache-2.0` / `MIT`）；第三方权重与数据集不在本仓分发，详见 [NOTICE.md](NOTICE.md)。
