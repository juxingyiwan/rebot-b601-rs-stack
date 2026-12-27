[← Back to Repository Root](../README.md) · [Evo-RLT Deep Dive](evo_rlt_deep_dive.md)

# ScrewBulb Contact-Safe Manipulation Mechanics & Evo-RLT Motivation

*Dual failure-mode analysis on Seeed ReBot B601-RS · FSL 5W E27 bulb (`Ø50×94 mm`) · `Wall-OSS-0.5` SFT (`step 005892`)*

---

## 1. Why "Harder Metal Grippers" Fail

In fixed-socket light-bulb unscrewing, `Wall-OSS-0.5 step 005892` (SFT) achieves high unscrewing completion, yet practical deployment demands **zero object damage, zero slip-drop, and re-installability**. Simply replacing compliant jaws with rigid metal jaws triggers two coupled contact failures:

1. **Rigid-gripper paradox**: stiffer jaws transmit eccentric/shallow-grasp parasitic bending moments directly into the bulb's thin-walled aluminum **E27 screw shell**, plastically denting or ovalizing the threads so the bulb can no longer be screwed back in.
2. **Open-side slip ejection**: parallel jaws lack lateral mechanical stops. Under horizontal axis offset, clamping force against a smooth curved bulb surface generates a net lateral ejection force — **clamping harder pushes the bulb out faster**.

Therefore, policy-level contact-safe optimization via **Evo-RLT** (jointly regulating coaxial alignment, grasp depth, and contact torque) is required.

---

## 2. Two Physical Failure Modes (1:1 CAD Projections)

### 2.1 Front View: Eccentric Shallow Grasp → Thin-Walled E27 Shell Deformation

![Front-view 1:1 CAD schematic showing E27 screw shell deformation under shallow eccentric grasp](../assets/evo_rlt/fig0_bulb_damage_schematic_clean.png)

Left: coaxial deep grasp (`L_short = 46.0 mm`), pure axial torque `T_z` keeps the E27 shell intact. Right: upward drift (`ΔZ = +6.1 mm`) with tilt (`θ = 12°`); lateral prying force `F_lat` acts across an elongated lever arm `L_bulb = 52.1 mm` (`1.13×`), creating root bending moment `M_base` that plastically crushes the aluminum E27 threads:

$$M_{\text{base}} = F_{\text{lat}} \cdot L_{\text{bulb}}, \qquad \sigma_{\text{shell}} \propto \frac{M_{\text{base}}}{R_{\text{E27}}^{2}\,t_{\text{wall}}}$$

### 2.2 Side View: Axis Offset → Open-Side Slip Ejection

![Side-view 1:1 CAD schematic showing smooth bulb slip ejection under axis offset](../assets/evo_rlt/fig0_bulb_slip_schematic_clean.png)

Left: opposing jaws centered on the maximum diameter — normal forces cancel laterally. Right: lateral offset `Δx` (wrist vertical `θ = 0°`, e.g., `Δx ≈ 14.7 mm` at `α = 36°`, rising to `α = 49.5°` at `Δx = 19 mm` on `R_bulb = 25 mm`); top-view inset shows jaws tangent to an eccentric arc, summing both normal forces `F_n` into a net leftward ejection force `F_eject`:

$$F_{\text{eject}} = 2 F_n \sin\alpha \quad \left(\sin\alpha = \frac{\Delta x}{R_{\text{bulb}}}\right), \qquad \text{slip instability: }\tan\alpha > \mu$$

---

## 3. Real-Robot Telemetry & Kinematic Evidence

![Parasitic wrench amplification, height drift, and eccentric orbit measurements](../assets/evo_rlt/fig1_bulb_parasitic_wrench.png)

Using `B601HomeGeometry` 3D forward kinematics and 7-axis measured motor torque telemetry (evaluation vs 50-episode socket reference; `n = 1,429` FK-aligned contact samples within `1,725` total evaluation steps):

- **Shallow-grasp upward drift**: grasp height drifted upward from the `50`-demo reference (`Z = 35.7 mm`) across consecutive turns (`42.4 → 53.1 → 59.5 mm`, `ΔZ = +17–24 mm`, peak `78.8 mm`), directly increasing bending moment arm `L_bulb`.
- **Eccentric tilting & `3.0×` lateral wrench amplification**: coaxial tilt climbed from demo mean `4.6°` to `9.1°–13.25°`, tracing eccentric orbits of `10.7–15.3 mm` (max horizontal offset `27.9 mm`). Lateral bending-torque sum `|τ_pan| + |τ_wflex| + |τ_wyaw|` median jumped **`3.0×`** from deep grasp (`Z < 32 mm`, `n=90`, **`1.15 Nm`**) to shallow grasp (`Z > 55 mm`, `n=249`, **`3.45 Nm`**), peaking at **`7.86 Nm`** (`s=832, Z=52.4 mm`).
- **Over-driven radial clamping**: demo clamping exhibited `cmd − obs = −143.3°` (eval `−128°`), leaving **`19.8%`** of steps (`341 / 1,725`) in hard-squeeze stall (`|τ_grip| > 3.0 Nm`, peak `−3.55 Nm`). Under axis offset, excess `F_n` simultaneously accelerates E27 shell crushing and linearly scales `F_eject`.

### Supporting Kinematic & Tracking Diagnostics

| 3D Contact Point FK | Joint Tracking Stress | Grasp Pose vs Demonstrations |
| :---: | :---: | :---: |
| ![3D contact point FK](../assets/evo_rlt/fig2_3d_contact_point_fk.png) | ![Joint tracking stress](../assets/evo_rlt/fig3_joint_tracking_stress.png) | ![Grasp pose vs demos](../assets/evo_rlt/fig5_grasp_pose_vs_demos.png) |

---

## 4. RLT Contact-Safety Optimization Targets

Combining low-level soft torque/position guards with dual-CAN HIL corrective demonstrations and explicit contact-safety penalties (`max(0, Z − Z_safe)`, `θ_tilt`, `ΔXY`, `Σ|τ_lat|`, and `|g_cmd − g_obs|`):

| Contact-Safety Metric | SFT Baseline (Measured) | RLT Target |
| --- | :---: | :---: |
| Grasp height `Z` (controls `L_bulb`) | `42.4 → 59.5 mm` (`+17–24 mm` vs demos) | `30–40 mm` deep-grasp band |
| Coaxial tilt `θ` / orbit radius `r_max` | Peak `13.25°` / `10.7–15.3 mm` (`ΔXY ≤ 27.9 mm`) | `θ < 5°` / tight coaxiality |
| Lateral parasitic wrench `Σ\|τ_lat\|` | Median `3.45 Nm` (deep `1.15 Nm`), peak `7.86 Nm` | `< 1.5 Nm` envelope |
| Gripper hard-squeeze share (`\|τ_grip\| > 3.0 Nm`) | `19.8%` (`341 / 1,725`, over-drive `−128°`) | Eliminate hard stall |
| Object integrity & re-installability | Risk of E27 deformation / side slip | Damage-free, zero drop, re-installable |

Pairing the chunk-anchor relative-action `Wall-OSS-0.5` adapter with Evo-RLT post-training (`RL-Token 10k` → `Chunk AC 50k`, `beta=0.3` → dual-CAN HIL) improved real-robot success from **`8/10` (`Wall-OSS-0.5` SFT)** to **`10/10` (HIL `r01`, `10` online episodes)** (details in [evo_rlt_deep_dive.md](evo_rlt_deep_dive.md)).
