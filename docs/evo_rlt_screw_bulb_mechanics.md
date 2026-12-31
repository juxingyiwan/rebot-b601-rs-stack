[← Back to Repository Root](../README.md) · [Evo-RLT Deep Dive](evo_rlt_deep_dive.md)

# ScrewBulb Contact-Safe Manipulation Mechanics & Evo-RLT Motivation

*Diagnostic failure-mode analysis on encoder-zeroed Seeed ReBot B601-RS · FSL 5W E27 bulb (`Ø50×94 mm`) · `Wall-OSS-0.5` SFT (`step 005892`)*

---

## 1. Why "Harder Metal Grippers" Fail

In fixed-socket light-bulb unscrewing, `Wall-OSS-0.5 step 005892` (SFT) achieves `8/10` task completion, yet practical deployment demands **zero object damage, zero slip-drop, and re-installability**. Simply replacing compliant jaws with rigid metal jaws triggers two coupled contact failures:

1. **Rigid-gripper paradox**: stiffer jaws transmit eccentric/shallow-grasp lateral loads directly into the bulb's thin-walled aluminum **E27 screw shell**, plastically denting or ovalizing the threads so the bulb can no longer be screwed back in.
2. **Open-side slip ejection**: parallel jaws lack lateral mechanical stops. Under sufficient horizontal axis offset relative to jaw pad width and friction, clamping force against a smooth curved bulb surface generates a net lateral ejection force — once the slip threshold is exceeded, **clamping harder pushes the bulb out faster**.

This motivates policy-level contact-safe optimization (jointly regulating coaxial alignment, grasp depth, and contact torque) alongside iterative HIL-RL (**Evo-RLT**).

---

## 2. Two Physical Failure Modes (1:1 CAD Projections)

### 2.1 Front View: Eccentric Shallow Grasp → Thin-Walled E27 Shell Deformation

![Front-view 1:1 CAD schematic showing E27 screw shell deformation under shallow eccentric grasp](../assets/evo_rlt/fig0_bulb_damage_schematic_clean.png)

Left: coaxial deep grasp (`L_short = 46.0 mm`), pure axial torque `T_z` keeps the E27 shell intact. Right: upward drift (`ΔZ = +6.1 mm`) with tilt (`θ = 12°`); lateral prying force `F_lat` acts across an elongated lever arm `L_bulb = 52.1 mm` (`1.13×`), creating root bending moment `M_base` that plastically crushes the aluminum E27 threads:

$$M_{\text{base}} = F_{\text{lat}} \cdot L_{\text{bulb}}, \qquad \sigma_{\text{shell}} \propto \frac{M_{\text{base}}}{R_{\text{E27}}^{2}\,t_{\text{wall}}}$$

### 2.2 Side View: Axis Offset → Open-Side Slip Ejection

![Side-view 1:1 CAD schematic showing smooth bulb slip ejection under axis offset](../assets/evo_rlt/fig0_bulb_slip_schematic_clean.png)

Left: opposing parallel jaws centered on the maximum diameter — normal forces cancel laterally. Right: under horizontal axis offset `Δx` with flat jaw pad width `w_pad` on a curved bulb of radius `R_bulb = 25 mm`, once the bulb center leaves the flat pad region (`|Δx| > w_pad / 2`), contact shifts onto the **jaw edge/corner**, yielding an effective contact angle `α` and net lateral ejection force `F_net` including Coulomb friction `μ`:

$$\sin\alpha = \frac{\max(0, |\Delta x| - w_{\text{pad}}/2)}{R_{\text{bulb}}}, \qquad F_{\text{net}} = 2 F_n (\sin\alpha - \mu\cos\alpha)$$

Increasing clamping force `F_n` accelerates lateral slip ejection **only once `tan α > μ`**; below that friction cone, normal clamping resists lateral ejection.

---

## 3. Real-Robot Telemetry & Kinematic Evidence

![Motor-current lateral joint-torque proxy, height drift, and eccentric orbit measurements](../assets/evo_rlt/fig1_bulb_parasitic_wrench.png)

**Measurement scope and sensor limitation**: B601-RS has **no 6-axis wrist force/torque (F/T) sensor**. All torque numbers below come from **1 single `94.5 s` (`1,725`-step) SFT evaluation rollout** contrasted against the `50`-demo reference cluster (`n = 1,429` FK-aligned demo-cluster points in `fig1` Panel B, not evaluation step count). The scalar sum `|τ_pan| + |τ_wflex| + |τ_wyaw|` is an **uncompensated motor-current-estimated lateral joint-torque proxy**: it sums raw joint torques across **different lever arms** without subtracting gravity torque $g(q)$, so it is a qualitative stress indicator rather than a calibrated bending moment at the E27 socket.

- **Grasp-height progression & E27 pitch coupling**: grasp height moved upward from the `50`-demo reference (`Z = 35.7 mm`) across loaded unscrewing cycles (`42.4 → 49.0 [Cycle 3] → 53.1 mm`), while the **non-contact empty-clamp return segment** (`Seg 7`) reached `59.5 mm` (peak `78.8 mm`). Note that part of the upward rise during unscrewing is coupled with E27 thread pitch (`p ≈ 3.63 mm/rev` axial travel as the bulb exits the socket); late-stage torque drop in `fig1` Panel C corresponds to thread release and the unloaded `Seg 7` transit.
- **Eccentric tilting & `3.0×` torque-proxy jump**: coaxial tilt climbed from demo mean `4.6°` to `9.1°–13.25°`, tracing eccentric orbits of `10.7–15.3 mm` (max horizontal offset `27.9 mm`). Comparing deep grasp (`Z < 32 mm`, **`n = 90` rollout steps**) against high/shallow height (`Z > 55 mm`, **`n = 249` rollout steps**, which overlaps late-turn / unloaded peaks visible in `fig3`), median uncompensated lateral joint-torque proxy rose **`3.0×`** (`1.15 → 3.45 Nm`, peak **`7.86 Nm`** at `s=832, Z=52.4 mm`).
- **Over-driven radial clamping**: demo clamping exhibited `cmd − obs = −143.3°` (eval `−128°`), leaving **`19.8%`** of steps (`341 / 1,725`) in hard-squeeze stall (`|τ_grip| > 3.0 Nm`, peak `−3.55 Nm`). Beyond `tan α > μ`, excess `F_n` simultaneously increases shell-crushing load and scales `F_net`.

### Supporting Kinematic & Tracking Diagnostics

| 3D Contact Point FK | Joint Tracking Stress | Grasp Pose vs Demonstrations |
| :---: | :---: | :---: |
| ![3D contact point FK](../assets/evo_rlt/fig2_3d_contact_point_fk.png) | ![Joint tracking stress](../assets/evo_rlt/fig3_joint_tracking_stress.png) | ![Grasp pose vs demos](../assets/evo_rlt/fig5_grasp_pose_vs_demos.png) |

---

## 4. Diagnostic Motivation & Future Contact-Safety Reward Design

> **Implementation transparency**: In the current **`ScrewBulb r01`** release, **none** of the five shaped contact-safety penalties below are implemented in training code — `r01` trains purely on **sparse `0/1` terminal episode reward plus HIL corrective demonstrations** (and current replay datasets do **not** record `state.torq`). Post-RLT torque telemetry has not yet been collected. The table below captures diagnostic observations from the SFT rollout and proposed future reward-shaping targets (`max(0, Z − Z_safe)`, `θ_tilt`, `ΔXY`, `Σ|τ_lat|`, and `|g_cmd − g_obs|`):

| Contact-Safety Metric | SFT Diagnostic Rollout (`1` rollout, `1,725` steps) | Future Reward-Shaping Target (Not Implemented in `r01`) |
| --- | :---: | :---: |
| Grasp height `Z` (controls `L_bulb` + pitch rise) | Cycles `42.4 → 49.0 → 53.1 mm`; empty-clamp `Seg 7: 59.5 mm` | `30–40 mm` deep-grasp band (pitch-compensated) |
| Coaxial tilt `θ` / orbit radius `r_max` | Peak `13.25°` / `10.7–15.3 mm` (`ΔXY ≤ 27.9 mm`) | `θ < 5°` / tight coaxiality |
| Lateral joint-torque proxy `Σ\|τ_lat\|` | Median `3.45 Nm` (deep `1.15 Nm`), peak `7.86 Nm` | `< 1.5 Nm` gravity-compensated envelope |
| Gripper hard-squeeze share (`\|τ_grip\| > 3.0 Nm`) | `19.8%` (`341 / 1,725`, over-drive `−128°`) | Reduce hard stall via bounded closing torque |
| Object integrity & re-installability | Risk of E27 deformation / side slip | Damage-free, zero drop, re-installable |

Using the chunk-anchor relative-action `Wall-OSS-0.5` adapter and iterative offline-to-online HIL-RL (`RL-Token 10k` → `Chunk AC 50k`, `beta=0.3` → `10` HIL corrective episodes → offline re-training), **`r01`** reached **`10/10` (`n=10` pilot, `0%`-HIL fully autonomous evaluation)** vs **`8/10`** (`Wall-OSS-0.5` SFT) — see [evo_rlt_deep_dive.md](evo_rlt_deep_dive.md).
