<div align="center">

# ReBot B601-RS 具身智能工程栈

<p>
  围绕同一台编码器回零（encoder-zeroed）的 <strong>Seeed ReBot B601-RS</strong>（6 自由度机械臂 + 1 自由度夹爪，7 维动作），<br>
  统一实现具身操作智能体（Robot-Use Agent, RUA）、迭代式人机协同强化学习（HIL-RL）、世界动作模型（WAM）与实时 VLA 控制。
</p>

<p>
  <a href="https://github.com/juxingyiwan/rebot-b601-rs-stack/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/juxingyiwan/rebot-b601-rs-stack/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-475569?style=flat-square" alt="License"></a>
  <a href="https://github.com/Seeed-Projects/reBot-DevArm"><img src="https://img.shields.io/badge/Robot-Seeed_B601--RS-0F766E?style=flat-square" alt="Robot"></a>
  <a href="data/README.md"><img src="https://img.shields.io/badge/Data-LeRobot_v3.0-1D4ED8?style=flat-square" alt="Data"></a>
</p>

<p>
  <a href="README.md"><strong>English</strong></a> |
  <a href="#agents">RUA</a> ·
  <a href="#evo-rlt">Evo-RLT (HIL-RL)</a> ·
  <a href="#wam">WAM</a> ·
  <a href="#vla">Wall-OSS-0.5 (VLA)</a> ·
  <a href="#benchmark">跨范式对比</a> ·
  <a href="#packages">子包总览</a> ·
  <a href="docs/architecture.md">系统架构</a>
</p>

</div>

| 范式 | 框架栈 | 核心结果 | 验证口径 |
| --- | --- | --- | --- |
| **RUA** | uni-robot-agent · XR-Harness | 各 **3/3** (pilot, Direct) | 0 条示教 · 复合拧灯泡入盒 |
| **HIL-RL** | Evo-RLT（RL-Token + Chunk AC） | **3/10 → 7/10** · **8/10 → 10/10** | 离线重训后 0%-HIL 自主评测 |
| **WAM** | Cosmos Policy · FastWAM | 3 任务真机演示 | 定性部署验证 · 无搜索/MPC |
| **VLA** | Wall-OSS-0.5（Flow RTC） | **8/10** 拧灯泡 · **98.2%** LIBERO | 真机 SFT + 仿真基准 |

<a id="uni-robot-agent"></a>
<a id="agents"></a>

## RUA — uni-robot-agent 与 XR-Harness

在同一台 B601-RS 实验台上对比两条零示教 RUA 路线，均在 Direct `clean` 模式下完成复合拧灯泡入盒任务：

| 框架 | 架构与隔离 | 真机结果与说明 |
| --- | --- | --- |
| **uni-robot-agent** | 单卡 RTX 3090 三进程隔离（B601 环境服务、零依赖纯 PyTorch Wall-OSS-0.5 Actor 服务、Agent CLI）；`+35/-10` 上游补丁（`deferred_step_observation`）+ `verified_mode0` 原子停机 | **3/3 (pilot)**，均耗 19.2 min，4.93M tok/次（缓存 97.7%）；`clean_hybrid` 完成 15.3 s 烟雾联调 |
| **XR-Harness** | 单进程解耦 RAP v3 gRPC 适配；上游 0 文件落盘修改（`4156958d`），`MetaPathFinder` 运行时补丁（`xr_b601_platform_patch.py`）对齐原子快照，默认 `--probe` 启动 | **3/3 (pilot)**，均耗 13.5 min，3.21M tok/次（缓存 96.2%）— **Token -35%**、思考耗时 -41%、总耗时 -30% |

<sub>任务指令：“Unscrew the light bulb without letting it drop and place it inside the black rectangular box.”（各 n=3，Direct <code>clean</code> 模式，0 条示教）。两条路线共享同一前沿 VLM 基座与推理配置（型号脱敏）；XR-Harness 额外调用本地 SAM3 视觉分割服务。uni-robot-agent 的 <code>clean_hybrid</code> 端到端任务评测待补。</sub>

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <img src="assets/rua/rua_unscrew_bulb_to_box.gif" width="100%" alt="uni-robot-agent 拧灯泡防掉落入盒">
      <br><sub><b>uni-robot-agent</b> · 全程 19:26（59.1 s 加速剪辑）</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/xr_harness/xr_harness_unscrew_bulb_to_box.gif" width="100%" alt="XR-Harness 拧灯泡防掉落入盒">
      <br><sub><b>XR-Harness</b> · 全程 11:29（41.0 s 加速剪辑）</sub>
    </td>
  </tr>
</table>

**文档：** [uni-robot-agent 复现包](rua/B601_RS_over_uni-robot-agent/README.md) · [uni-robot-agent 架构报告](docs/rua_hybrid_agent.md) · [XR-Harness 复现包](rua/B601_RS_over_XR-Harness/README.md) · [XR-Harness 架构报告](docs/xr_harness_b601.md)

<a id="evo-rlt"></a>

## 迭代式离线转在线 HIL-RL — Evo-RLT

基于双 CAN 人机协同介入（HIL）的 RL-Token + Chunk Actor-Critic 后训练闭环：先采集纠偏数据，离线迭代重训后执行 **0%-HIL** 纯自主评测：

| 维度 | 关键发现 |
| --- | --- |
| **自主评测收益** | Cube2Box（Exp G2）：**3/10 → 7/10**（带外漂移 +14.2% → +0.85%）；ScrewBulb（`r01`）：经 chunk-anchor 相对臂动作后 **8/10 → 10/10** |
| **控制与推理节拍** | `defer_encoding` 在线回放（1.65 ms）、推理无条件懒分词（55.6 → 1.54 ms，36× 加速）与 `arm_startup_warmup` RTC 代际隔离 |
| **接触力学动机** | 1:1 CAD 双视角投影与遥测表明，浅抓上漂使侧向关节力矩代理量（基于电机电流估算，未作重力补偿）放大 **3.0×**（1.15 → 3.45 Nm，峰 7.86 Nm） |

<sub>每轮均强制 <code>model_updates_during_recording=False</code>（采集期间不在线更新权重）；Stage 4 为纯离线 Chunk AC，仅使用稀疏 0/1 终态奖励（<code>r01</code> 未实现接触塑形奖励，亦未记录 <code>state.torq</code>）。ScrewBulb <code>r01</code> 为 n=10 试点（10 条 HIL 纠偏，无 HIL-DAgger 对照，后测力矩遥测待补），块内下发节拍 30 Hz、<code>rtc=false</code>（同步前向 ~560 ms &gt; 333 ms 10 步块，有效闭环率 ~11.4 Hz）；Cube2Box 开启 <code>rtc=true</code>。力学遥测来自单条 94.5 s SFT rollout（深抓 n=90、浅抓 n=249；n=1,429 属 50 条示教簇）。</sub>

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <img src="assets/evo_rlt/evo_rlt_cube2box_hil.gif" width="100%" alt="Evo-RLT Cube2Box HIL 采集轮">
      <br><sub><b>Cube2Box HIL 采集轮</b> · Exp G2 <code>r02</code> · 1.5×</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/evo_rlt/evo_rlt_screw_bulb_hil.gif" width="100%" alt="Evo-RLT ScrewBulb HIL 采集轮">
      <br><sub><b>ScrewBulb HIL 采集轮</b> · <code>r01</code> · 3×</sub>
    </td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td width="33.3%" align="center">
      <img src="assets/evo_rlt/fig0_bulb_damage_schematic_clean.png" width="100%" alt="E27 螺口形变正视图 CAD">
      <br><sub><b>E27 螺口形变</b> · 正视图 1:1 CAD</sub>
    </td>
    <td width="33.3%" align="center">
      <img src="assets/evo_rlt/fig0_bulb_slip_schematic_clean.png" width="100%" alt="光滑圆体侧面滑脱侧视图 CAD">
      <br><sub><b>侧面滑脱挤出</b> · 侧视图 1:1 CAD</sub>
    </td>
    <td width="33.3%" align="center">
      <img src="assets/evo_rlt/fig1_bulb_parasitic_wrench.png" width="100%" alt="侧向关节力矩代理量遥测">
      <br><sub><b>侧向力矩代理量</b> · 电流估算（未作重力补偿）</sub>
    </td>
  </tr>
</table>

<details>
<summary>Exp G1 → G2 迭代失稳根因复盘（锯齿抖动、空间坍缩与链式漂移）</summary>

- **锯齿抖动**（`beta=0.02`）：排除人工示教抖动，定位到 70 维扁平 MLP Critic 奖励高频 ReLU 扰动；`actor_smooth_weight=0.5` 虽去抖但诱发整块上抬抓空，已回退。
- **空间坍缩与链式漂移**：早期正样本仅覆盖离线 `shoulder_pan` 跨度的 1/5，链式续训将带外误差放大至 +14.2%。
- **稳定配方**：回归 `beta=0.3`、50:50 混采、每轮从干净离线基线重启，配合 6 宫格空间×旋转 HIL 采集，将带外漂移压至 **+0.85%**，0%-HIL 自主评测由 **3/10 → 7/10**。

</details>

**文档：** [复现包](vla+rl/B601_RS_over_Evo-RLT/README.md) · [快速上手](vla+rl/B601_RS_over_Evo-RLT/QUICKSTART.md) · [Evo-RLT 深度剖析](docs/evo_rlt_deep_dive.md) · [接触力学机理](docs/evo_rlt_screw_bulb_mechanics.md)

<a id="wam"></a>

## 世界动作模型（WAM）— Cosmos Policy 与 FastWAM

两条视频世界动作模型路线已完成无测试时搜索/MPC 的直接策略真机定性部署验证（系统性 k/N 成功率与分块延迟评测待补）：

| 模型 | 骨干与动作空间 | 部署与验证 |
| --- | --- | --- |
| **Cosmos Policy**（基础直出策略） | Cosmos-Predict2-2B，200 集数据（85,973 帧，真实 t+16 未来帧）；16×7 关节块、5 步去噪、8 步执行 | 本地回环 HTTP 解耦（`serial` 块间停顿，块内目标 30 Hz）、`front_home`、Robot Init · 283 项通过（49 组） |
| **FastWAM** | Wan2.2-TI2V-5B + ActionDiT，预测 7 维基座系 EE-Delta 并实时锚定实测 FK | Guided RTC、SHA-256 源码溯源审计 · **432** 项 CPU 回归测试 |

<table width="100%">
  <tr>
    <td width="33.3%" align="center">
      <img src="assets/cosmos_policy/cosmos_cube_to_bowl.gif" width="100%" alt="Cosmos Policy 抓取方块入碗">
      <br><sub><b>方块入碗</b> · Cosmos Policy · 3×</sub>
    </td>
    <td width="33.3%" align="center">
      <img src="assets/cosmos_policy/cosmos_pen_to_box.gif" width="100%" alt="Cosmos Policy 抓取笔入盒">
      <br><sub><b>抓笔入盒</b> · Cosmos Policy · 3×</sub>
    </td>
    <td width="33.3%" align="center">
      <img src="assets/cosmos_policy/cosmos_cube_into_drawer.gif" width="100%" alt="Cosmos Policy 抓取方块入顶层抽屉">
      <br><sub><b>方块入顶层抽屉</b> · Cosmos Policy · 3×</sub>
    </td>
  </tr>
</table>

<details>
<summary>Cosmos-Predict2-2B 未来帧诊断可视化（<i>t</i>+16，不改变执行动作）</summary>

<p align="center">
  <img src="assets/cosmos_policy/cosmos_wam_future_drawer.gif" width="76%" alt="Cosmos Policy WAM 未来帧诊断">
  <br><sub><b>未来帧诊断预测</b> · <i>t</i>+16 世界模型推演（仅作诊断可视化）</sub>
</p>

</details>

<table width="100%">
  <tr>
    <td width="33.3%" align="center">
      <a href="https://juxingyiwan.github.io/fastwam/#cube"><img src="assets/fastwam/fastwam-cube-rtc.gif" width="100%" alt="FastWAM 方块入碗"></a>
      <br><sub><b>方块入碗</b> · FastWAM RTC · 1× · <a href="https://juxingyiwan.github.io/fastwam/#cube">↗ HD</a></sub>
    </td>
    <td width="33.3%" align="center">
      <a href="https://juxingyiwan.github.io/fastwam/#pen"><img src="assets/fastwam/fastwam-pen-rtc.gif" width="100%" alt="FastWAM 抓笔入盒"></a>
      <br><sub><b>抓笔入盒</b> · FastWAM RTC · 1× · <a href="https://juxingyiwan.github.io/fastwam/#pen">↗ HD</a></sub>
    </td>
    <td width="33.3%" align="center">
      <a href="https://juxingyiwan.github.io/fastwam/#drawer"><img src="assets/fastwam/fastwam-drawer-rtc.gif" width="100%" alt="FastWAM 方块入顶层抽屉"></a>
      <br><sub><b>方块入顶层抽屉</b> · FastWAM RTC · 1× · <a href="https://juxingyiwan.github.io/fastwam/#drawer">↗ HD</a></sub>
    </td>
  </tr>
</table>

**文档：** [Cosmos Policy 复现包](wam/B601_RS_over_Cosmos-Policy/README.md) · [Cosmos Policy 文档](docs/cosmos_policy_b601.md) · [FastWAM 入口](wam/B601_RS_over_FastWAM/README.md) · [FastWAM 独立仓](https://github.com/juxingyiwan/fastwam)

<a id="vla"></a>

## 实时 VLA 控制 — Wall-OSS-0.5

面向长程拧灯泡任务的 Flow RTC 实时动作块适配，覆盖标准室内光与强阳光反光扰动，并完成仿真基准验证：LIBERO **98.2%**、RoboTwin 2.0 **(5-task subset: Clean 78.0% / Rand 86.6%)**。

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <a href="https://juxingyiwan.github.io/wall-x/showcase.html#bulb"><img src="assets/wall_x/rebot_unscrew_the_light_bulb.gif" width="100%" alt="Wall-OSS-0.5 标准室内光拧灯泡"></a>
      <br><sub><b>拧灯泡</b> · 标准室内光 · <a href="https://juxingyiwan.github.io/wall-x/showcase.html#bulb">↗ HD</a></sub>
    </td>
    <td width="50%" align="center">
      <a href="https://juxingyiwan.github.io/wall-x/showcase.html#bulb-lighting"><img src="assets/wall_x/rebot_unscrew_the_light_bulb_lighting.gif" width="100%" alt="Wall-OSS-0.5 强阳光反光拧灯泡"></a>
      <br><sub><b>拧灯泡</b> · 强阳光与反光扰动 · <a href="https://juxingyiwan.github.io/wall-x/showcase.html#bulb-lighting">↗ HD</a></sub>
    </td>
  </tr>
</table>

<details>
<summary>Flow RTC 开关对比与 LIBERO 训练 Loss 曲线</summary>

<p align="center">
  <a href="https://juxingyiwan.github.io/wall-x/#rtc"><img src="assets/wall_x/rebot_walloss05_rtc_comparison.gif" width="72%" alt="Flow RTC 开关对比"></a>
  <br><sub><b>Flow RTC 开关对比</b> · 左：开启，右：关闭 · <a href="https://juxingyiwan.github.io/wall-x/#rtc">↗ HD</a></sub>
</p>

<p align="center">
  <img src="assets/wall_x/libero_training_loss.png" width="72%" alt="LIBERO 训练 flow loss 对比">
  <br><sub><b>LIBERO 训练 Flow Loss</b> · Wall-OSS-0.5 与 Qwen2.5-VL-3B 初始化对比</sub>
</p>

</details>

**文档：** [Wall-OSS-0.5 入口](vla/B601_RS_over_Wall-OSS-0.5/README.md) · [Wall-X 独立仓](https://github.com/juxingyiwan/wall-x)

<a id="benchmark"></a>

## 跨范式对比 — 拧灯泡真机基准

在同一台实验台上横向对比任务口径、数据门槛、真机结果、单次耗时与算力／Token 开销（不依赖 API 标价）：

| 方案 | 任务与数据 | 真机结果 | 单次耗时 | 算力与开销 |
| --- | --- | :---: | :---: | --- |
| **Wall-OSS-0.5**<br>VLA（SFT） | 拧下放桌面（n=10）<br>50 条遥操（47k 帧） | **80%**<br>（8/10） | **~40–47 s**<br>30 Hz 连续闭环 | 训练：3× A800 × 17.1 h（~51.4 GPU·h）<br>推理：单卡 RTX 3090（0 API） |
| **Evo-RLT**<br>HIL-RL | 拧下放桌面（n=10，试点）<br>复用 50 条 + 10 条 HIL | **100%**<br>（10/10，0%-HIL*） | **~48 s**<br>~11.4 Hz 闭环† | 增量训练：单卡 RTX 3090（~4.4 h）<br>推理：单卡 RTX 3090（0 API） |
| **uni-robot-agent**<br>RUA（Direct） | 拧下防掉落入黑盒（n=3）<br>0 条示教（`clean`） | **3/3**<br>(pilot) | **19.2 min**<br>929 s / 207 s‡ | 训练：0<br>推理：**4.93M** tok/次（缓存 97.7%） |
| **XR-Harness**<br>RUA（Direct + SAM3） | 拧下防掉落入黑盒（n=3）<br>0 条示教（`clean`） | **3/3**<br>(pilot) | **13.5 min**<br>546 s / 261 s‡ | 训练：0<br>推理：**3.21M** tok/次（缓存 96.2%） |

**核心权衡：**
- **本地 VLA 与 HIL-RL**：Wall-OSS-0.5 执行最快（~40–47 s）、抗强光且零 API 开销；Evo-RLT 叠加 10 条 HIL 纠偏后自主评测升至 10/10（试点尚无 HIL-DAgger 对照及后测力矩遥测）。
- **零示教 RUA**：两条路线均在 0 条示教下完成更难的防掉落入盒任务；XR-Harness 在同基座下引入本地 SAM3 后，Token **-35%**、思考耗时 **-41%**、总耗时 **-30%**、请求 -20%。

<sub>* Evo-RLT 成绩为基于 HIL 纠偏数据离线迭代重训后的 0%-HIL 纯自主评测（<code>model_updates_during_recording=False</code>，Stage 4 为纯离线 Chunk AC）。† 块内下发节拍 30 Hz，<code>rtc=false</code>（同步前向 ~560 ms &gt; 333 ms 10 步块）。‡ 思考／工具耗时拆解；两条 RUA 路线共享同一前沿 VLM 基座与推理配置（型号脱敏），XR-Harness 额外调用本地 SAM3 视觉分割服务。uni-robot-agent 的 19.2 min 为 12 月 31 日同批 3 次运行均值（16.00 / 20.85 / 20.70 min）。</sub>

<a id="infrastructure"></a>

## 可复现感知与硬件安全基座

- **双 AprilTag 固定像素 2D 视角对齐**（[`tools/apriltag_camera_align/`](tools/apriltag_camera_align/README.md)）— 固定像素 Web 工具（默认模式无内参、无 3D SE(3)、无手眼外参），支持 2D/3D 阈值解耦、运行时分辨率切换、光流兜底与原子备份（**130** 项 pytest 测试）。
- **统一控制与数据契约**（[`data/README.md`](data/README.md)）— LeRobot v3.0（30 Hz）、`q_phys = q_lerobot_cmd * [1, 1, -1, -1, -1, 1, 6]`、统一 CAN 独占锁（`B601_CAN_LOCK_PATH`）、前探归位（`front_home`）与固定随机种子 6 轴 Robot Init 扰动。
- **真机安全红线**（[`SECURITY.md`](SECURITY.md)）— 先离线验证后实机、显式 `--allow-motion --operator-authorized` / `--execute --operator-authorized` 授权门禁、`front_home` 与夹爪归零堵转安全停机（fail-closed）、按负载分档热包络（Cosmos 65°C、Evo-RLT 65/70°C、uni-robot-agent / XR-Harness 115/125/135°C）与 `verified_mode0` 失能核验。

<a id="packages"></a>

## 子包总览与目录结构

| 子包 | 范式 | 核心已验证结果 | 交付形态 |
| --- | --- | --- | --- |
| [`rua/B601_RS_over_uni-robot-agent`](rua/B601_RS_over_uni-robot-agent/README.md) | RUA | Direct `clean` **3/3 (pilot)**；`clean_hybrid` 15.3 s 烟雾联调（`verified_mode0`） | 完整包（`patch + overlay`） |
| [`rua/B601_RS_over_XR-Harness`](rua/B601_RS_over_XR-Harness/README.md) | RUA · RAP v3 | Direct `clean` **3/3 (pilot)**（Token -35% / 思考 -41%）；17 项单测 | 完整包（`overlay + runtime patch`） |
| [`vla+rl/B601_RS_over_Evo-RLT`](vla+rl/B601_RS_over_Evo-RLT/README.md) | 迭代式 HIL-RL | Cube2Box **3/10 → 7/10**；ScrewBulb **8/10 → 10/10**（0%-HIL，n=10 试点） | 完整包（`patch + overlay`） |
| [`wam/B601_RS_over_Cosmos-Policy`](wam/B601_RS_over_Cosmos-Policy/README.md) | WAM（基础直出） | 3 任务真机定性演示（200 集 / 85,973 帧）；283 项通过（49 组） | 完整包（`patch + overlay`） |
| [`wam/B601_RS_over_FastWAM`](wam/B601_RS_over_FastWAM/README.md) | WAM | 3 项真机 Guided RTC 定性演示；**432** 项 CPU 回归测试 | [独立主仓](https://github.com/juxingyiwan/fastwam) |
| [`vla/B601_RS_over_Wall-OSS-0.5`](vla/B601_RS_over_Wall-OSS-0.5/README.md) | VLA 与 Flow RTC | 标准与强光拧灯泡；LIBERO **98.2%** / RoboTwin 5 任务子集 | [独立主仓](https://github.com/juxingyiwan/wall-x) |
| [`tools/apriltag_camera_align`](tools/apriltag_camera_align/README.md) | 感知工具 | 双码固定像素 2D 视角对齐 Web 工具；**130** 项 pytest 测试 | 独立工具 |

```text
rua/ · vla+rl/ · wam/ · vla/             # 四大范式子包（patch + overlay + config.sh 或独立入口）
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

基于 [`MINT-SJTU/Evo-RLT`](https://github.com/MINT-SJTU/Evo-RLT)、[`Open-RUA/uni-robot-agent`](https://github.com/Open-RUA/uni-robot-agent)、[`X-Square-Robot/xr-harness`](https://github.com/X-Square-Robot/xr-harness)、[`NVlabs/cosmos-policy`](https://github.com/NVlabs/cosmos-policy)、[`X-Square-Robot/wall-x`](https://github.com/X-Square-Robot/wall-x)、[`yuantianyuan01/FastWAM`](https://github.com/yuantianyuan01/FastWAM)、[`Seeed-Projects/reBot-DevArm`](https://github.com/Seeed-Projects/reBot-DevArm) 与 [`huggingface/lerobot`](https://github.com/huggingface/lerobot) 构建。原创代码、工具与文档采用 Apache-2.0（[LICENSE](LICENSE)）；上游补丁遵循各上游原协议（Apache-2.0 / MIT）；第三方权重与数据集不在本仓分发，详见 [NOTICE.md](NOTICE.md)。
