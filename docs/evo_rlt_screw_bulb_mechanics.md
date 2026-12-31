[← Back to Repository Root](../README.md) · [Evo-RLT Deep Dive](evo_rlt_deep_dive.md)

# ScrewBulb Contact-Safe Manipulation Mechanics & Evo-RLT Motivation

*Diagnostic failure-mode analysis on encoder-zeroed Seeed ReBot B601-RS · FSL 5W E27 bulb (Ø50×94 mm) · Wall-OSS-0.5 SFT (step 005892)*

## 1. Why "Harder Metal Grippers" Fail

In fixed-socket light-bulb unscrewing, Wall-OSS-0.5 step 005892 (SFT) achieves 8/10 task completion, yet practical deployment demands **zero object damage, zero slip-drop, and re-installability**. Simply replacing compliant jaws with rigid metal jaws triggers two coupled contact failures:

1. **Rigid-gripper paradox**: stiffer jaws transmit eccentric/shallow-grasp lateral loads directly into the bulb's thin-walled aluminum E27 screw shell, plastically denting or ovalizing the threads so the bulb can no longer be screwed back in.
2. **Open-side slip ejection**: parallel jaws lack lateral mechanical stops. Under sufficient horizontal axis offset relative to jaw pad width and friction, clamping force against a smooth curved bulb surface generates a net lateral ejection force — once the slip threshold is exceeded, clamping harder pushes the bulb out faster.

This motivates policy-level contact-safe optimization (jointly regulating coaxial alignment, grasp depth, and contact torque) alongside iterative HIL-RL (Evo-RLT).

## 2. Two Physical Failure Modes (1:1 CAD Projections)

### 2.1 Front View: Eccentric Shallow Grasp → Thin-Walled E27 Shell Deformation

![Front-view 1:1 CAD schematic showing E27 screw shell deformation under shallow eccentric grasp](../assets/evo_rlt/fig0_bulb_damage_schematic_clean.png)

Left: coaxial deep grasp ($L_{\text{short}} = 46.0\text{ mm}$), pure axial torque $T_z$ keeps the E27 shell intact. Right: upward drift ($\Delta Z = +6.1\text{ mm}$) with tilt ($\theta = 12^\circ$); lateral prying force $F_{\text{lat}}$ acts across an elongated lever arm $L_{\text{bulb}} = 52.1\text{ mm}$ ($1.13\times$), creating root bending moment $M_{\text{base}}$ that plastically crushes the aluminum E27 threads:

$$M_{\text{base}} = F_{\text{lat}} \cdot L_{\text{bulb}}, \qquad \sigma_{\text{shell}} \propto \frac{M_{\text{base}}}{R_{\text{E27}}^{2}\,t_{\text{wall}}}$$

### 2.2 Side View: Axis Offset → Open-Side Slip Ejection

![Side-view 1:1 CAD schematic showing smooth bulb slip ejection under axis offset](../assets/evo_rlt/fig0_bulb_slip_schematic_clean.png)

Left: opposing parallel jaws centered on the maximum diameter — normal forces cancel laterally. Right: under horizontal axis offset $\Delta x$ with flat jaw pad width $w_{\text{pad}}$ on a curved bulb of radius $R_{\text{bulb}} = 25\text{ mm}$, once the bulb center leaves the flat pad region ($|\Delta x| > w_{\text{pad}} / 2$), contact shifts onto the jaw edge/corner, yielding an effective contact angle $\alpha$ and net lateral ejection force $F_{\text{net}}$ including Coulomb friction $\mu$:

$$\sin\alpha = \frac{\max(0, |\Delta x| - w_{\text{pad}}/2)}{R_{\text{bulb}}}, \qquad F_{\text{net}} = 2 F_n (\sin\alpha - \mu\cos\alpha)$$

Increasing clamping force $F_n$ accelerates lateral slip ejection **only once $\tan\alpha > \mu$**; below that friction cone, normal clamping resists lateral ejection.

## 3. Real-Robot Telemetry & Kinematic Evidence

![Motor-current lateral joint-torque proxy, height drift, and eccentric orbit measurements](../assets/evo_rlt/fig1_bulb_parasitic_wrench.png)

**Measurement scope and sensor limitation**: B601-RS has **no 6-axis wrist force/torque (F/T) sensor**. All torque numbers below come from 1 single 94.5 s (1,725-step) SFT evaluation rollout executed with `rtc=false` (53 synchronous inference pauses of ~0.56 s), contrasted against the 50-demo reference cluster ($n = 1{,}429$ FK-aligned demo-cluster points in Figure 1 Panel B, not evaluation step count). The scalar sum $|\tau_{\text{pan}}| + |\tau_{\text{wflex}}| + |\tau_{\text{wyaw}}|$ is an uncompensated motor-current-estimated lateral joint-torque proxy: it sums raw joint torques across different lever arms without subtracting gravity torque $g(q)$, so it is a qualitative stress indicator rather than a calibrated bending moment at the E27 socket. *(Note: the historical title embedded inside `fig1_bulb_parasitic_wrench.png` uses the phrase "parasitic wrench"; treat that plot strictly as the uncompensated joint-torque proxy defined here.)*

- **Grasp-height progression & E27 pitch coupling**: grasp height moved upward from the 50-demo reference ($Z = 35.7\text{ mm}$) across loaded unscrewing cycles in non-monotonic order (**Cycle 1: $42.4\text{ mm}$ → Cycle 2: $53.1\text{ mm}$ → Cycle 3: $49.0\text{ mm}$**), while the non-contact empty-clamp return segment (Seg 7) reached $59.5\text{ mm}$ (peak $78.8\text{ mm}$). Part of the upward rise during unscrewing is coupled with E27 thread pitch ($p \approx 3.63\text{ mm/rev}$ axial travel as the bulb exits the socket); late-stage torque drop in Figure 1 Panel C corresponds to thread release and the unloaded Seg 7 transit (where `fig3` also shows $293.7^\circ$ gripper over-open $> 270^\circ$ command clamp).
- **Eccentric tilting & 3.0× torque-proxy jump**: coaxial tilt climbed from demo mean $4.6^\circ$ to $9.1^\circ\text{–}13.25^\circ$, tracing eccentric orbits of $10.7\text{–}15.3\text{ mm}$ (max horizontal offset $27.9\text{ mm}$). Comparing deep grasp ($Z < 32\text{ mm}$, **$n = 90$** rollout steps) against high/shallow height ($Z > 55\text{ mm}$, **$n = 249$** rollout steps, overlapping late-turn / unloaded peaks visible in Figure 3), median uncompensated lateral joint-torque proxy rose **3.0×** ($1.15 \rightarrow 3.45\text{ Nm}$, peak $7.86\text{ Nm}$ at step 832, $Z = 52.4\text{ mm}$).
- **Over-driven radial clamping**: demo clamping exhibited $\text{cmd} - \text{obs} = -143.3^\circ$ (eval $-128^\circ$), leaving **19.8%** of steps (341 / 1,725) in hard-squeeze stall ($|\tau_{\text{grip}}| > 3.0\text{ Nm}$, peak $-3.55\text{ Nm}$). Beyond $\tan\alpha > \mu$, excess $F_n$ simultaneously increases shell-crushing load and scales $F_{\text{net}}$.

### Supporting Kinematic & Tracking Diagnostics

<table width="100%">
  <tr>
    <td width="33.3%" align="center">
      <img src="../assets/evo_rlt/fig2_3d_contact_point_fk.png" width="100%" alt="3D contact point FK">
      <br><sub><b>3D Contact Point FK</b> · workspace orbit</sub>
    </td>
    <td width="33.3%" align="center">
      <img src="../assets/evo_rlt/fig3_joint_tracking_stress.png" width="100%" alt="Joint tracking stress">
      <br><sub><b>Joint Tracking Stress</b> · loaded vs. Seg 7</sub>
    </td>
    <td width="33.3%" align="center">
      <img src="../assets/evo_rlt/fig5_grasp_pose_vs_demos.png" width="100%" alt="Grasp pose vs demonstrations">
      <br><sub><b>Grasp Pose vs. Demos</b> · height &amp; tilt drift</sub>
    </td>
  </tr>
</table>

## 4. Diagnostic Motivation & Future Contact-Safety Reward Design

> [!NOTE]
> **Implementation transparency**: In the current ScrewBulb `r01` release, **none** of the five shaped contact-safety penalties below are implemented in training code — `r01` trains purely on sparse 0/1 terminal episode reward plus HIL corrective demonstrations, and current replay datasets do not record `state.torq`. Post-RLT torque telemetry has not yet been collected. The table below captures SFT rollout diagnostics alongside proposed future reward-shaping targets ($\max(0, Z - Z_{\text{safe}})$, $\theta_{\text{tilt}}$, $\Delta XY$, $\Sigma|\tau_{\text{lat}}|$, and $|g_{\text{cmd}} - g_{\text{obs}}|$).

| Contact-Safety Metric | SFT Diagnostic Rollout (1 rollout, 1,725 steps) | Future Reward-Shaping Target (Not in `r01`) |
| --- | :---: | :---: |
| Grasp height $Z$ (controls $L_{\text{bulb}}$ + pitch rise) | Cycle 1: $42.4$ → Cycle 2: $53.1$ → Cycle 3: $49.0\text{ mm}$; empty Seg 7: $59.5\text{ mm}$ | $30\text{–}40\text{ mm}$ deep-grasp band (pitch-compensated) |
| Coaxial tilt $\theta$ / orbit radius $r_{\max}$ | Peak $13.25^\circ$ / $10.7\text{–}15.3\text{ mm}$ ($\Delta XY \le 27.9\text{ mm}$) | $\theta < 5^\circ$ / tight coaxiality |
| Lateral joint-torque proxy $\Sigma|\tau_{\text{lat}}|$ | Median $3.45\text{ Nm}$ (deep $1.15\text{ Nm}$), peak $7.86\text{ Nm}$ | $< 1.5\text{ Nm}$ gravity-compensated envelope |
| Gripper hard-squeeze share ($|\tau_{\text{grip}}| > 3.0\text{ Nm}$) | 19.8% (341 / 1,725, over-drive $-128^\circ$) | Reduce hard stall via bounded closing torque |
| Object integrity & re-installability | Risk of E27 deformation / side slip | Damage-free, zero drop, re-installable |

Using the chunk-anchor relative-action Wall-OSS-0.5 adapter and iterative offline-to-online HIL-RL (RL-Token 10k → Chunk AC 50k, `beta=0.3` → 10 HIL corrective episodes → offline re-training), `r01` reached **10/10** (*n*=10 pilot, 0%-HIL fully autonomous evaluation) vs. 8/10 (Wall-OSS-0.5 SFT) — see [evo_rlt_deep_dive.md](evo_rlt_deep_dive.md).
